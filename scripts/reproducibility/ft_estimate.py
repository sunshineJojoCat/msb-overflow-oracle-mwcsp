"""Surface-code estimate of one complete Min Width run (tab:ft_estimate; R1-M4, R1-M10).

Assumptions, all from the cited sources:
- circuit-level physical error p = 1e-3 (Litinski, Quantum 3, 205 (2019), Table 1) and a code cycle of 1 us (Litinski,
  Quantum 3, 128 (2019));
- logical error per tile and code cycle p_L(d) = 0.1 (100 p)^((d+1)/2) (Litinski 2019, Eq. 7);
- data qubits in a fast block of 2n + sqrt(8n) + 1 tiles, 2 d^2 physical qubits per tile, one magic state consumed per
  time step of about d code cycles (Litinski, Quantum 3, 128 (2019));
- magic states from one factory of Litinski 2019, Table 1 (p = 1e-3): the row with the fewest qubits whose output error
  meets the budget; T gates run one after another, each taking max(factory cycles, d) code cycles;
- every arbitrary rotation (the R_y of A_init) is synthesized with 3 log2(1/eps) T gates, the typical T-count of
  Ross and Selinger, QIC 16, 901 (2016);
- total failure budget 0.1, split equally between faulty magic states, rotation synthesis and data-qubit errors.

The same estimate is made for the recommended design (recommended_rows; its random-graph circuits are built here).

Instances: the five benchmarks at their optimal R (circuits built and counted here) and the N = 20 and N = 50 random
graphs of large_scale_resources.json at R_max. A circuit with R_max iterations cannot be built, so its T-count is
R_max x the T-count of a run with R = 1; on the two benchmarks with R = 2 this is 0.3-1.0 % below the counted value
(fact r_times_T1_vs_counted).

Run: .venv/bin/python scripts/reproducibility/ft_estimate.py [--table]
"""
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "baselines"))

from extend_table_scaling import random_connected_weighted_graph
from ft_resources import ft_counts
from variant_resources import without_measurements
from verify_table2 import TOPOLOGIES, classical_best_score, create_min_width_oracle

ROOT = pathlib.Path(__file__).resolve().parents[2]
TABLE = ROOT / "paper" / "tables" / "ft_estimate.tex"
LARGE = ROOT / "results" / "large_scale_resources.json"
K = 3
P_PHYS, CYCLE_S, BUDGET = 1e-3, 1e-6, 0.1
# Litinski 2019, Table 1, p_phys = 1e-3: (protocol, output error per magic state, physical qubits, code cycles per state)
FACTORIES = [
    ("(15-to-1)_{17,7,7}", 4.5e-8, 4_620, 42.6),
    ("(15-to-1)^6_{13,5,5} x (20-to-4)_{23,11,13}", 1.4e-10, 43_300, 130),
    ("(15-to-1)^4_{13,5,5} x (20-to-4)_{27,13,15}", 2.6e-11, 46_800, 157),
    ("(15-to-1)^6_{11,5,5} x (15-to-1)_{25,11,11}", 2.7e-12, 30_700, 82.5),
    ("(15-to-1)^6_{13,5,5} x (15-to-1)_{29,11,13}", 3.3e-14, 39_100, 97.5),
    ("(15-to-1)^6_{17,7,7} x (15-to-1)_{41,17,17}", 4.5e-20, 73_400, 128),
]


def p_logical(d):
    return 0.1 * (100 * P_PHYS) ** ((d + 1) / 2)


def estimate(n, t_count, rotations):
    share = BUDGET / 3
    t_per_rot = math.ceil(3 * math.log2(rotations / share)) if rotations else 0
    t_total = t_count + rotations * t_per_rot
    name, p_out, f_qubits, f_cycles = min((f for f in FACTORIES if f[1] * t_total <= share), key=lambda f: f[2])
    tiles = 2 * n + math.ceil(math.sqrt(8 * n)) + 1
    d = 3
    while tiles * t_total * max(f_cycles, d) * p_logical(d) > share:
        d += 2
    cycles = t_total * max(f_cycles, d)
    return dict(n=n, T=t_count, rotations=rotations, t_per_rot=t_per_rot, T_total=t_total, factory=name,
                factory_qubits=f_qubits, d=d, tiles=tiles, physical=tiles * 2 * d * d + f_qubits, seconds=cycles * CYCLE_S)


def rows():
    out = []
    for name, N, _, edges in TOPOLOGIES:
        T = classical_best_score(N, K, edges)
        n_opt = sum(1 for c in range(K ** N) if score(c, N, edges) == T)
        R = math.floor(math.pi / 4 * math.sqrt(K ** N / n_opt))
        qc = create_min_width_oracle(N, K, edges, T, R)
        c = ft_counts(without_measurements(qc))
        T1 = ft_counts(without_measurements(create_min_width_oracle(N, K, edges, T, 1)))["T"]
        out.append(dict(instance=name, N=N, R=R, T1=T1, **estimate(qc.num_qubits, c["T"], c["rotations"])))
    for r in json.loads(LARGE.read_text()):
        if r["N"] in (20, 50):
            mw = r["Min Width"]
            out.append(dict(instance=f"Random $N = {r['N']}$, seed {r['seed']}", N=r["N"], R=r["R_max"],
                            **estimate(mw["qubits"], mw["T"] * r["R_max"], r["N"] * (2 * r["R_max"] + 1))))
    return out


def recommended_rows():
    """The same estimate for the design Section V-E recommends (weighted_ablation.recommended_oracle), on the same
    instances and R, with the target of large_scale_resources.py (W_max) on the random graphs."""
    from weighted_ablation import recommended_oracle
    out = []
    for name, N, _, edges in TOPOLOGIES:
        T = classical_best_score(N, K, edges)
        n_opt = sum(1 for c in range(K ** N) if score(c, N, edges) == T)
        R = math.floor(math.pi / 4 * math.sqrt(K ** N / n_opt))
        qc, adder = recommended_oracle(N, edges, T, R)
        c = ft_counts(without_measurements(qc))
        out.append(dict(instance=name, N=N, R=R, adder=adder, **estimate(qc.num_qubits, c["T"], c["rotations"])))
    for r in json.loads(LARGE.read_text()):
        if r["N"] in (20, 50):
            edges = random_connected_weighted_graph(r["N"], r["E"], r["seed"])
            qc, adder = recommended_oracle(r["N"], edges, r["T"], 1)
            T1 = ft_counts(without_measurements(qc))["T"]
            out.append(dict(instance=f"Random $N = {r['N']}$, seed {r['seed']}", N=r["N"], R=r["R_max"], adder=adder,
                            **estimate(qc.num_qubits, T1 * r["R_max"], r["N"] * (2 * r["R_max"] + 1))))
    return out


def score(c, N, edges):
    cols = [(c // K ** u) % K for u in range(N)]
    return sum(w for u, v, w in edges if cols[u] != cols[v])


def duration(s):
    if s >= 1000 * 3.156e7:
        e = math.floor(math.log10(s / 3.156e7))
        return f"${s / 3.156e7 / 10 ** e:.1f} \\times 10^{{{e}}}$ years"
    for unit, size in (("years", 3.156e7), ("days", 86400), ("h", 3600), ("min", 60), ("s", 1), ("ms", 1e-3)):
        if s >= size:
            return f"{s / size:.1f} {unit}" if s / size < 100 else f"{s / size:.0f} {unit}"
    return f"{s * 1e6:.0f} us"


def facts(rs):
    bench, n20 = rs[:5], [r for r in rs if r["N"] == 20]
    return dict(
        bench_physical=(min(r["physical"] for r in bench), max(r["physical"] for r in bench)),
        bench_seconds=(min(r["seconds"] for r in bench), max(r["seconds"] for r in bench)),
        bench_d=sorted({r["d"] for r in bench}),
        bench_factory=sorted({r["factory"] for r in bench}),
        rotation_T_share_bench=(min(r["rotations"] * r["t_per_rot"] / r["T_total"] for r in bench),
                                max(r["rotations"] * r["t_per_rot"] / r["T_total"] for r in bench)),
        n20_physical=(min(r["physical"] for r in n20), max(r["physical"] for r in n20)),
        n20_hours=(min(r["seconds"] for r in n20) / 3600, max(r["seconds"] for r in n20) / 3600),
        n20_d=sorted({r["d"] for r in n20}),
        n20_factory=sorted({r["factory"] for r in n20}),
        n50_years=min(r["seconds"] for r in rs if r["N"] == 50) / 3.156e7,
        factory_share_bench=(min(r["factory_qubits"] / r["physical"] for r in bench),
                             max(r["factory_qubits"] / r["physical"] for r in bench)),
        r_times_T1_vs_counted={r["instance"]: r["R"] * r["T1"] / r["T"] - 1 for r in bench if r["R"] > 1},
    )


def sci(x):
    e = math.floor(math.log10(x))
    return f"${x / 10 ** e:.1f} \\times 10^{{{e}}}$" if e >= 5 else f"{x:,}".replace(",", "{,}")


def rec_facts(rs, rec):
    pair = list(zip(rs, rec))
    bench, n20, n50 = pair[:5], [p for p in pair if p[0]["N"] == 20], [p for p in pair if p[0]["N"] == 50]
    rng = lambda xs: (min(xs), max(xs))
    return dict(
        rec_adders={b["instance"]: b["adder"] for _, b in pair},
        rec_bench_T_total_gain=rng([a["T_total"] / b["T_total"] for a, b in bench]),
        rec_bench_physical=rng([b["physical"] for _, b in bench]),
        rec_bench_seconds=rng([b["seconds"] for _, b in bench]),
        rec_extra_logical=rng([b["n"] - a["n"] for a, b in pair]),
        rec_n20_hours=rng([b["seconds"] / 3600 for _, b in n20]),
        rec_n20_physical=rng([b["physical"] for _, b in n20]),
        rec_large_T_total_gain=rng([a["T_total"] / b["T_total"] for a, b in n20 + n50]),
        rec_n50_years=min(b["seconds"] for _, b in n50) / 3.156e7,
    )


def table(rs, rec):
    lines = [r"""\begin{table*}[!t]
\caption{Surface-code estimate of one complete run of our Min Width oracle and of the recommended design of Section~\ref{sec:ablation} ($\mathcal{A}_\mathrm{init}$ with the ripple-carry comparator and the adder with fewer $T$ gates): the five benchmarks at their optimal $R$ and random graphs (Table~\ref{tab:scalability}) at $R_{\max}$. Assumptions: circuit-level error $p = 10^{-3}$ and a $1~\mu$s code cycle~\cite{litinski2019magic,litinski2019game}; logical error $0.1(100p)^{(d+1)/2}$ per tile and cycle~\cite[Eq.~(7)]{litinski2019magic}; data qubits in a fast block of $2n + \sqrt{8n} + 1$ tiles of $2d^2$ physical qubits~\cite{litinski2019game}; one magic-state factory from~\cite[Table~1]{litinski2019magic}, the smallest whose output error meets the budget, and $T$ gates applied one after another; each $R_y$ of $\mathcal{A}_\mathrm{init}$ synthesized with $3\log_2(1/\epsilon)$ $T$ gates~\cite{ross2016}; a failure budget of $0.1$ split equally between magic states, rotations and data qubits. Script: \texttt{ft\_estimate.py}.}
\label{tab:ft_estimate}
\centering
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l rrr rr r rr r}
\toprule
Instance & $R$ & Logical qubits & $T$-count & $R_y$ & $T$ incl.\ $R_y$ & Factory qubits & $d$ & Physical qubits & Run time \\
\midrule"""]
    for i, r in enumerate(rs + rec):
        if i == 0:
            lines.append("\\multicolumn{10}{l}{\\emph{Our Min Width oracle}} \\\\")
        elif i == len(rs):
            lines.append("\\midrule\n\\multicolumn{10}{l}{\\emph{Recommended design}} \\\\")
        elif i % len(rs) == 5:
            lines.append("\\cmidrule(lr){1-10}")
        lines.append(f"{r['instance']} & {sci(r['R'])} & {r['n']} & {sci(r['T'])} & {sci(r['rotations'])} & {sci(r['T_total'])} & "
                     f"{sci(r['factory_qubits'])} & {r['d']} & {sci(r['physical'])} & {duration(r['seconds'])} \\\\")
    lines.append("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    return "\n".join(lines)


def main():
    rs, rec = rows(), recommended_rows()
    for r in rs + rec:
        print(f"{r['instance'].replace('$', ''):<26} R={r['R']:<6} n={r['n']:<4} T={r['T']:<12} rot={r['rotations']:<7} "
              f"Ttot={r['T_total']:<12} {r['factory']:<46} d={r['d']:<3} phys={r['physical']:<8} {duration(r['seconds'])}")
    for k, v in {**facts(rs), **rec_facts(rs, rec)}.items():
        print(f"{k}: {v}")
    if "--table" in sys.argv:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(table(rs, rec))
        print(f"wrote {TABLE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
