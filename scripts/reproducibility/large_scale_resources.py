"""Resource counts for larger graphs (Table VIII, tab:scalability, and Fig. 8, fig_scaling.pdf).

Every number is counted on a constructed circuit (nothing is simulated or extrapolated): random connected graphs
from the Table III generator (|E| = ceil(2.4 N), integer weights in [1, 10], seeds 11 and 23) for
N in {6, 8, 10, 12, 20, 50, 100}; for N <= 12 these are exactly the Table III graphs. For each of the three oracle
variants we count qubits, depth and CNOTs (basis cx/id/rz/sx/x, level 3) and T-count and T-depth (exact Clifford+T,
ft_resources.py) of one complete run with R = 1. The Target only sets which Offset bits get an X gate: for N <= 12 we
use the brute-force optimum, as Table III does (so those rows equal Table III), and T = W_max for larger N. For K = 3 every optimal coloring has at least 6 color permutations that are also optimal, so
|S*| >= 6 and R <= R_max = floor(pi/4 * sqrt(3^N / 6)).

Run: .venv/bin/python scripts/reproducibility/large_scale_resources.py   (writes results/large_scale_resources.json)
     .venv/bin/python scripts/reproducibility/large_scale_resources.py --outputs   (table + figure from the JSON)
"""
import json
import math
import pathlib
import sys

from qiskit import transpile

from extend_table_scaling import random_connected_weighted_graph
from ft_resources import ft_counts
from variant_resources import without_measurements
from verify_table2 import (BASIS_GATES, SEED, belletti_auto_chunk_size, classical_best_score, create_balanced_oracle,
                           create_min_depth_oracle, create_min_width_oracle)

K = 3
ROOT = pathlib.Path(__file__).resolve().parents[2]
JSON = ROOT / "results" / "large_scale_resources.json"
TABLE = ROOT / "paper" / "tables" / "scalability.tex"
FIGURE = ROOT / "paper" / "fig_scaling.pdf"
SIZES, SEEDS, TABLE_SIZES = (6, 8, 10, 12, 20, 50, 100), (11, 23), (20, 50, 100)
VARIANTS = ("Min Width", "Min Depth", "Balanced")


def build(variant, N, edges, T):
    if variant == "Min Width":
        return create_min_width_oracle(N, K, edges, T, 1)
    if variant == "Min Depth":
        return create_min_depth_oracle(N, K, edges, T, 1)
    return create_balanced_oracle(N, K, edges, belletti_auto_chunk_size(len(edges)), T, 1)


def measure():
    rows = []
    for N in SIZES:
        for seed in SEEDS:
            edges = random_connected_weighted_graph(N, max(5, math.ceil(2.4 * N)), seed)
            W = sum(w for *_, w in edges)
            T = classical_best_score(N, K, edges) if N <= 12 else W
            row = dict(N=N, seed=seed, E=len(edges), W=W, S=math.ceil(math.log2(W + 1)) + 1,
                       T=T, R_max=math.floor(math.pi / 4 * math.sqrt(K ** N / 6)))
            for v in VARIANTS:
                qc = build(v, N, edges, T)
                t = transpile(qc, basis_gates=BASIS_GATES, optimization_level=3, seed_transpiler=SEED)
                row[v] = dict(qubits=qc.num_qubits, depth=t.depth(), cx=t.count_ops().get("cx", 0),
                              **ft_counts(without_measurements(qc)))
            rows.append(row)
            print(f"N={N:<4}seed={seed:<3}|E|={len(edges):<4}S={row['S']:<3}" + " ".join(
                f"{v}: Q={row[v]['qubits']} D={row[v]['depth']} T={row[v]['T']} Td={row[v]['T_depth']}" for v in VARIANTS),
                flush=True)
    return rows


def sci(x):
    e = math.floor(math.log10(x))
    return f"${x / 10 ** e:.1f} \\times 10^{{{e}}}$"


def table(rows):
    lines = [r"""\begin{table*}[!t]
\caption{Resources counted on constructed circuits for larger random graphs ($|E| = \lceil 2.4N \rceil$, weights in $[1, 10]$, the generator of Table~\ref{tab:scaling_measured}): one complete run with $R = 1$. Nothing is simulated or extrapolated; the Target, which only sets the Offset $X$ gates, is $T = W_{\max}$. $T$-count and $T$-depth from the exact Clifford$+T$ decomposition (Section~\ref{sec:ft_resources}). $R_{\max} = \lfloor \frac{\pi}{4}\sqrt{3^N/6} \rfloor$ bounds the iteration count, since every optimum comes with at least $6$ color permutations. Script: \texttt{large\_scale\_resources.py}.}
\label{tab:scalability}
\centering
\setlength{\tabcolsep}{4pt}
\begin{tabular}{rrrr rrrr rr rr r}
\toprule
& & & & \multicolumn{4}{c}{Min Width} & \multicolumn{2}{c}{Min Depth} & \multicolumn{2}{c}{Balanced} & \\
\cmidrule(lr){5-8} \cmidrule(lr){9-10} \cmidrule(lr){11-12}
$N$ & seed & $|E|$ & $S$ & Qubits & CNOTs & $T$-count & $T$-depth & Qubits & $T$-depth & Qubits & $T$-depth & $R_{\max}$ \\
\midrule"""]
    for r in rows:
        if r["N"] not in TABLE_SIZES:
            continue
        mw, md, bal = r["Min Width"], r["Min Depth"], r["Balanced"]
        lines.append(f"{r['N']} & {r['seed']} & {r['E']} & {r['S']} & {mw['qubits']} & {sci(mw['cx'])} & {sci(mw['T'])} & "
                     f"{sci(mw['T_depth'])} & {md['qubits']} & {sci(md['T_depth'])} & {bal['qubits']} & {sci(bal['T_depth'])} & "
                     f"{sci(r['R_max'])} \\\\")
    lines.append("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    return "\n".join(lines)


def facts(rows):
    big = [r for r in rows if r["N"] in TABLE_SIZES]
    out = {}
    for N in TABLE_SIZES:
        rs = [r for r in big if r["N"] == N]
        out[N] = dict(
            T_depth=(min(r["Min Width"]["T_depth"] for r in rs), max(r["Min Width"]["T_depth"] for r in rs)),
            T=(min(r["Min Width"]["T"] for r in rs), max(r["Min Width"]["T"] for r in rs)),
            run_T=(min(r["Min Width"]["T"] * r["R_max"] for r in rs), max(r["Min Width"]["T"] * r["R_max"] for r in rs)),
            R_max=rs[0]["R_max"], S=rs[0]["S"], qubits_mw=rs[0]["Min Width"]["qubits"],
            md_over_mw_qubits=rs[0]["Min Depth"]["qubits"] / rs[0]["Min Width"]["qubits"])
    md = [100 * (r["Min Width"]["T_depth"] - r["Min Depth"]["T_depth"]) / r["Min Width"]["T_depth"] for r in big]
    out["md_T_depth_saving_pct"] = (min(md), max(md))
    out["max_T_depth_spread_pct_all_N"] = max_T_depth_spread(rows)
    return out


def max_T_depth_spread(rows):
    """Largest relative T-depth difference (%) of Min Depth or Balanced from Min Width over all rows."""
    return max(100 * abs(r[v]["T_depth"] - r["Min Width"]["T_depth"]) / r["Min Width"]["T_depth"]
               for r in rows for v in ("Min Depth", "Balanced"))


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"Min Width": "#2a78d6", "Min Depth": "#eb6834", "Balanced": "#1baf7a"}  # validated categorical slots 1-3
    markers = {"Min Width": "o", "Min Depth": "s", "Balanced": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))  # full text width, so 8 pt labels print at 8 pt
    for ax, metric, label in ((axes[0], "qubits", "Qubits"), (axes[1], "T_depth", "$T$-depth (run with $R = 1$)")):
        for v in VARIANTS:
            mean = [sum(r[v][metric] for r in rows if r["N"] == N) / len(SEEDS) for N in SIZES]  # mean of the two seeds
            ax.plot(SIZES, mean, color=colors[v], lw=1.5, marker=markers[v], ms=6, mec="white", mew=0.8, label=v)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(N) for N in SIZES])
        ax.minorticks_off()
        ax.set_xlabel("Number of nodes $N$ ($|E| = \\lceil 2.4N \\rceil$)", color="#333333")
        ax.set_ylabel(label, color="#333333")
        ax.tick_params(colors="#555555", labelsize=8)
        ax.grid(True, which="major", color="#dddddd", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks([20, 50, 100, 200, 400])
    axes[0].set_yticklabels(["20", "50", "100", "200", "400"])
    spread = max_T_depth_spread(rows)
    axes[1].text(0.04, 0.93, f"the three variants differ by at most {spread:.1f}%", transform=axes[1].transAxes, fontsize=8,
                 color="#555555", va="top")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE)
    plt.close(fig)


def main():
    if "--outputs" in sys.argv:
        rows = json.loads(JSON.read_text())
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(table(rows))
        figure(rows)
        print(f"wrote {TABLE.relative_to(ROOT)} and {FIGURE.relative_to(ROOT)}")
        for k, v in facts(rows).items():
            print(k, v)
        return
    rows = measure()
    JSON.write_text(json.dumps(rows, indent=1))
    print(f"wrote {JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
