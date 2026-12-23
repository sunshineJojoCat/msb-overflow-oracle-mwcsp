"""Where the Unweighted CSP Oracle saves against Belletti's oracle, block by block (tab:csp_savings; R1-m7).

One Grover iteration of each oracle is rebuilt block by block from the functions of belletti_vs_state_prep.py, and the
concatenation is asserted to equal the iteration of belletti_original / belletti_with_our_state_prep gate for gate.
Each block is costed on its own (CNOTs after transpilation as in Table II, T-count from the exact Clifford+T pipeline)
with the same fragment settings as block_breakdown.py (no qubit is assumed to be |0>); a block that occurs twice
(compute and uncompute) is costed once per occurrence.

Run: .venv/bin/python scripts/baselines/csp_savings.py [--table]
"""
import pathlib
import sys

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reproducibility"))
from belletti_vs_state_prep import (apply_a_init, apply_a_init_inv, belletti_original,  # noqa: E402
                                    belletti_with_our_state_prep, per_edge_check, per_edge_check_inv, per_node_valid,
                                    per_node_valid_inv)
from block_breakdown import cost, signature  # noqa: E402
from verify_table2 import TOPOLOGIES  # noqa: E402

TABLE = HERE.parents[1] / "paper" / "tables" / "csp_savings.tex"
Q = 2
BLOCKS = ("node checks", "edge checks", "phase MCX", "diffuser")


def iteration(N, edges, csp):
    coloring = QuantumRegister(N * Q, "color")
    node_anc = QuantumRegister(N, "nodev")
    edge_anc = QuantumRegister(len(edges), "edgev")
    phase = QuantumRegister(1, "phase")
    regs = [coloring, edge_anc, phase] if csp else [coloring, node_anc, edge_anc, phase]
    qc = QuantumCircuit(*regs, ClassicalRegister(N * Q, "c"))
    segs = {b: [] for b in BLOCKS}

    def block(name, fn):
        start = len(qc.data)
        fn()
        segs[name].append(qc.data[start:])

    nodes = lambda inv: lambda: [(per_node_valid_inv if inv else per_node_valid)(qc, coloring, node_anc, v, Q) for v in range(N)]
    checks = lambda inv: lambda: [(per_edge_check_inv if inv else per_edge_check)(qc, coloring, edge_anc, i, u, v, Q)
                                  for i, (u, v) in (reversed(list(enumerate(edges))) if inv else enumerate(edges))]
    if not csp:
        block("node checks", nodes(False))
    block("edge checks", checks(False))
    block("phase MCX", lambda: qc.mcx(list(edge_anc) if csp else list(node_anc) + list(edge_anc), phase[0]))
    block("edge checks", checks(True))
    if not csp:
        block("node checks", nodes(True))

    def diffuser():
        pairs = [[coloring[v * Q], coloring[v * Q + 1]] for v in range(N)]
        if csp:
            for p in pairs:
                apply_a_init_inv(qc, p)
        else:
            qc.h(coloring)
        qc.x(coloring)
        qc.h(coloring[-1]); qc.mcx(coloring[:-1], coloring[-1]); qc.h(coloring[-1])
        qc.x(coloring)
        if csp:
            for p in pairs:
                apply_a_init(qc, p)
        else:
            qc.h(coloring)
    block("diffuser", diffuser)
    return qc, segs


def breakdown(N, edges, csp):
    qc, segs = iteration(N, edges, csp)
    ref = (belletti_with_our_state_prep if csp else belletti_original)(N, edges, 1)
    body = [ci for ci in ref.data if ci.operation.name != "measure"]
    prefix = len(body) - len(qc.data)
    assert signature(ref, body[prefix:]) == signature(qc, qc.data), "rebuilt iteration differs from the reference oracle"
    out = {}
    for name, occurrences in segs.items():
        total = dict(cx=0, T=0)
        for instrs in occurrences:  # costed one occurrence at a time: a compute next to its uncompute would cancel
            part = qc.copy_empty_like()
            for ci in instrs:
                part.append(ci)
            c = cost(part)
            total = {m: total[m] + c[m] for m in total}
        out[name] = total
    out["iteration"] = {m: v for m, v in cost(qc).items() if m in ("cx", "T")}
    return out


def rows():
    out = []
    for name, N, _, edges in TOPOLOGIES:
        e = [(u, v) for u, v, _ in edges]
        out.append(dict(graph=name, N=N, E=len(e), bell=breakdown(N, e, False), csp=breakdown(N, e, True)))
    return out


def facts(rs):
    f = {}
    for m in ("cx", "T"):
        f[f"node_share_{m}"] = (min(r["bell"]["node checks"][m] / r["bell"]["iteration"][m] for r in rs),
                               max(r["bell"]["node checks"][m] / r["bell"]["iteration"][m] for r in rs))
        f[f"phase_saving_{m}"] = (min(r["bell"]["phase MCX"][m] - r["csp"]["phase MCX"][m] for r in rs),
                                 max(r["bell"]["phase MCX"][m] - r["csp"]["phase MCX"][m] for r in rs))
        f[f"diffuser_extra_{m}"] = (min(r["csp"]["diffuser"][m] - r["bell"]["diffuser"][m] for r in rs),
                                   max(r["csp"]["diffuser"][m] - r["bell"]["diffuser"][m] for r in rs))
        f[f"net_saving_{m}"] = (min(1 - r["csp"]["iteration"][m] / r["bell"]["iteration"][m] for r in rs),
                               max(1 - r["csp"]["iteration"][m] / r["bell"]["iteration"][m] for r in rs))
    f["edge_checks_identical"] = all(r["bell"]["edge checks"] == r["csp"]["edge checks"] for r in rs)
    f["blocks_sum_to_iteration_cx_T"] = all(sum(r[o][b][m] for b in BLOCKS) >= r[o]["iteration"][m]
                                            for r in rs for o in ("bell", "csp") for m in ("cx", "T"))
    return f


def table(rs):
    lines = [r"""\begin{table}[!t]
\caption{CNOT count and $T$-count of one Grover iteration of Belletti's oracle (B) and the Unweighted CSP Oracle (C), block by block. Each block is transpiled on its own as in Table~\ref{tab:breakdown}; the edge checks are identical in both and are omitted. Node checks: the per-node invalid-color checkers with their uncompute, which $\mathcal{A}_\mathrm{init}$ removes. Phase: the MCX over all flags ($|V|+|E|$ controls in B, $|E|$ in C). Diffuser: $H$ (B) or $\mathcal{A}_\mathrm{init}$ (C) around the reflection. Iteration: the whole iteration transpiled at once. Script: \texttt{csp\_savings.py}.}
\label{tab:csp_savings}
\centering
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{l r rr rr rr}
\toprule
& Node checks & \multicolumn{2}{c}{Phase} & \multicolumn{2}{c}{Diffuser} & \multicolumn{2}{c}{Iteration} \\
\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8}
Graph & B & B & C & B & C & B & C \\
\midrule"""]
    for m, label in (("cx", "CNOTs"), ("T", "$T$-count")):
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{label}}}}} \\\\")
        for r in rs:
            b, c = r["bell"], r["csp"]
            lines.append(f"{r['graph']} & {b['node checks'][m]} & {b['phase MCX'][m]} & {c['phase MCX'][m]} & {b['diffuser'][m]} & "
                         f"{c['diffuser'][m]} & {b['iteration'][m]} & {c['iteration'][m]} \\\\")
        if m == "cx":
            lines.append("\\midrule")
    lines.append("\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n")
    return "\n".join(lines)


def main():
    rs = rows()
    for r in rs:
        print(r["graph"].replace("$", ""))
        for o in ("bell", "csp"):
            print(f"  {o:<5}" + "  ".join(f"{b}: cx={r[o][b]['cx']} T={r[o][b]['T']}" for b in (*BLOCKS, "iteration")))
    for k, v in facts(rs).items():
        print(f"{k}: {v}")
    if "--table" in sys.argv:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(table(rs))
        print(f"wrote paper/tables/{TABLE.name}")


if __name__ == "__main__":
    main()
