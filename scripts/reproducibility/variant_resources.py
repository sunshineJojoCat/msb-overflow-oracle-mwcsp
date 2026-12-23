"""Table II (tab:results_n): qubits, depth, CNOT count, T-count, T-depth and arbitrary rotations of the Min Width,
Min Depth and Balanced oracles on the five benchmarks (one complete run with R = 1: initial state preparation, one
iteration, measurement).

Depth and CNOT count: basis cx/id/rz/sx/x, level 3, fixed seed (no backend: identical to paper_ratios.py, which
also passes the AerSimulator target, on every benchmark, and not limited to 30 qubits). T-count, T-depth and rotations use the exact Clifford+T pipeline of
ft_resources.py on the same circuit without the final measurements.

Run: .venv/bin/python scripts/reproducibility/variant_resources.py [--table]   (--table writes paper/tables/variants.tex)
"""
import math
import pathlib
import sys

from qiskit import transpile
from qiskit.transpiler import CouplingMap

from ft_resources import ft_counts
from verify_table2 import (BASIS_GATES, SEED, TOPOLOGIES, belletti_auto_chunk_size, classical_best_score,
                           create_balanced_oracle, create_min_depth_oracle, create_min_width_oracle)

K = 3
TABLE = pathlib.Path(__file__).resolve().parents[2] / "paper" / "tables" / "variants.tex"
VARIANTS = ("Min Width", "Min Depth", "Balanced")
HEAVY_HEX = CouplingMap.from_heavy_hex(7)  # 115 qubits, degree <= 3: the lattice family of IBM Eagle/Heron devices
ROUTING_SEEDS = (SEED, 1, 2, 3, 4, 5, 6, 7)


def build(variant, N, edges, T):
    if variant == "Min Width":
        return create_min_width_oracle(N, K, edges, T, 1)
    if variant == "Min Depth":
        return create_min_depth_oracle(N, K, edges, T, 1)
    return create_balanced_oracle(N, K, edges, belletti_auto_chunk_size(len(edges)), T, 1)


def without_measurements(qc):
    out = qc.copy_empty_like()
    for ci in qc.data:
        if ci.operation.name != "measure":
            out.append(ci)
    return out


def resources(qc):
    t = transpile(qc, basis_gates=BASIS_GATES, optimization_level=3, seed_transpiler=SEED)
    h = transpile(qc, coupling_map=HEAVY_HEX, basis_gates=BASIS_GATES, optimization_level=3, seed_transpiler=SEED)
    return dict(qubits=qc.num_qubits, depth=t.depth(), cx=t.count_ops().get("cx", 0), hh_depth=h.depth(),
                hh_cx=h.count_ops().get("cx", 0), **ft_counts(without_measurements(qc)))


def routing_seed_spread(N, edges, T, variant):
    """Relative spread (%) of the heavy-hex routed depth over ROUTING_SEEDS."""
    qc = build(variant, N, edges, T)
    ds = [transpile(qc, coupling_map=HEAVY_HEX, basis_gates=BASIS_GATES, optimization_level=3, seed_transpiler=s).depth()
          for s in ROUTING_SEEDS]
    return 100 * (max(ds) - min(ds)) / min(ds)


def rows():
    out = []
    for name, N, _, edges in TOPOLOGIES:
        T = classical_best_score(N, K, edges)
        for v in VARIANTS:
            out.append(dict(graph=name, variant=v, N=N, E=len(edges), **resources(build(v, N, edges, T))))
    return out


def facts(rs):
    """Changes of Min Depth and Balanced relative to Min Width (negative = smaller), per graph."""
    by = {(r["graph"], r["variant"]): r for r in rs}
    graphs = list(dict.fromkeys(r["graph"] for r in rs))
    out = {}
    for v in ("Min Depth", "Balanced"):
        rel = {m: [100 * (by[g, v][m] - by[g, "Min Width"][m]) / by[g, "Min Width"][m] for g in graphs]
               for m in ("depth", "T", "T_depth")}
        rel["extra_qubits"] = [by[g, v]["qubits"] - by[g, "Min Width"]["qubits"] for g in graphs]
        out[v] = {m: (min(x), max(x)) for m, x in rel.items()}
    out["heavy_hex_depth_factor"] = (min(r["hh_depth"] / r["depth"] for r in rs), max(r["hh_depth"] / r["depth"] for r in rs))
    out["heavy_hex_cx_factor"] = (min(r["hh_cx"] / r["cx"] for r in rs), max(r["hh_cx"] / r["cx"] for r in rs))
    out["min_width_lowest_qubits_x_T_depth"] = all(
        min(VARIANTS, key=lambda v: by[g, v]["qubits"] * by[g, v]["T_depth"]) == "Min Width" for g in graphs)
    return out


def n(x):
    return f"{x:,}".replace(",", "{,}")


def table(rs):
    lines = [r"""\begin{table}[!t]
\caption{Resources of the three oracle variants for one complete run with $R = 1$ (initial state preparation, one iteration, measurement). Depth and CNOT count after transpilation to $\{cx, id, rz, sx, x\}$; $T$-count and $T$-depth from the exact Clifford$+T$ decomposition of Section~\ref{sec:ft_resources}. Heavy-hex: routed onto a $115$-qubit heavy-hex lattice (Qiskit \texttt{CouplingMap.from\_heavy\_hex(7)}, the layout family of IBM Eagle and Heron devices) with SWAP insertion, same basis and seed. Balanced uses $C^*$ ancillae (Eq.~\eqref{eq:cstar}). Script: \texttt{variant\_resources.py}.}
\label{tab:results_n}
\centering
\setlength{\tabcolsep}{4pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{ll rrrrr rr}
\toprule
& & & \multicolumn{4}{c}{All-to-all} & \multicolumn{2}{c}{Heavy-hex} \\
\cmidrule(lr){4-7} \cmidrule(lr){8-9}
Graph $(N, |E|)$ & Variant & Qubits & Depth & CNOTs & $T$-count & $T$-depth & Depth & CNOTs \\"""]
    for i, r in enumerate(rs):
        if i % len(VARIANTS) == 0:
            lines.append("\\midrule")
        label = f"{r['graph']} ({r['N']}, {r['E']})" if i % len(VARIANTS) == 0 else ""
        lines.append(f"{label} & {r['variant']} & {r['qubits']} & {n(r['depth'])} & {n(r['cx'])} & {n(r['T'])} & {n(r['T_depth'])} & {n(r['hh_depth'])} & {n(r['hh_cx'])} \\\\")
    lines.append("\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n")
    return "\n".join(lines)


def main():
    rs = rows()
    print(f"{'Graph':<18}{'Variant':<11}{'Q':>4}{'depth':>7}{'CX':>7}{'T':>7}{'T-depth':>8}{'rot':>5}{'Q*T-depth':>11}{'HH depth':>9}{'HH CX':>7}")
    for r in rs:
        print(f"{r['graph'].replace('$', ''):<18}{r['variant']:<11}{r['qubits']:>4}{r['depth']:>7}{r['cx']:>7}{r['T']:>7}"
              f"{r['T_depth']:>8}{r['rotations']:>5}{r['qubits'] * r['T_depth']:>11}{r['hh_depth']:>9}{r['hh_cx']:>7}")
    for k, v in facts(rs).items():
        print(f"{k}: {v}")
    spread = max(routing_seed_spread(N, edges, classical_best_score(N, K, edges), v)
                 for _, N, _, edges in TOPOLOGIES for v in VARIANTS)
    print(f"heavy-hex routed depth, max spread over seeds {ROUTING_SEEDS}: {spread:.1f}%")
    if "--table" in sys.argv:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(table(rs))
        print(f"wrote paper/tables/{TABLE.name}")


if __name__ == "__main__":
    main()
