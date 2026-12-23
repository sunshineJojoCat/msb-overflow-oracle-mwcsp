"""Per-block cost of one Min Width Grover iteration (oracle + diffuser), for the five benchmarks.

The iteration is rebuilt with the same helpers as create_min_width_oracle while recording where each block starts
and ends; the script asserts that the recorded instruction list equals the oracle's own, gate for gate. Blocks run
one after another in the real circuit, so each contiguous segment is transpiled on its own and the segments of a
block are summed: a block's depth is its contribution to the serial schedule. "Replaced comparator" is the
S-control MCX that an exact-match comparator puts on the phase ancilla, the gate our one-CNOT comparator removes.

Run: .venv/bin/python scripts/reproducibility/block_breakdown.py [--table]   (--table writes paper/tables/block_breakdown.tex)
"""
import math
import pathlib
import sys

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.transpiler import generate_preset_pass_manager

from ft_resources import ft_counts
from verify_table2 import (BASIS_GATES, SEED, TOPOLOGIES, _create_superposition_subcircuit, add_constant, build_incrementor,
                           classical_best_score, create_min_width_oracle, dec_constant)

K = 3
TABLE = pathlib.Path(__file__).resolve().parents[2] / "paper" / "tables" / "block_breakdown.tex"
BLOCKS = ("check", "adder", "comparator", "offset", "state_prep", "reflection")


def iteration_segments(N, K, edges, T):
    """Return (circuit with init prefix + one iteration, prefix length, [(block, start, end), ...])."""
    q = math.ceil(math.log2(K))
    S = math.ceil(math.log2(sum(w for *_, w in edges) + 1)) + 1
    coloring, edge_anc = QuantumRegister(N * q, "color"), QuantumRegister(1, "edge_anc")
    counter, phase = QuantumRegister(S, "score"), QuantumRegister(1, "phase")
    qc = QuantumCircuit(coloring, edge_anc, counter, phase, ClassicalRegister(N * q, "c"))
    prep = QuantumCircuit(N * q, name="StatePrep")
    for i in range(N):
        prep.compose(_create_superposition_subcircuit(K, q), qubits=list(range(i * q, (i + 1) * q)), inplace=True)
    qc.compose(prep, qubits=coloring, inplace=True)
    qc.x(phase[0])
    qc.h(phase[0])
    prefix, segs = len(qc.data), []

    def block(name, build):
        start = len(qc.data)
        build()
        segs.append((name, start, len(qc.data)))

    offset_bits = [i for i, b in enumerate(reversed(bin(2 ** (S - 1) - T)[2:].zfill(S))) if b == "1"]

    def load_offset():
        for i in offset_bits:
            qc.x(counter[i])

    def check(u, v):
        def build():
            uq, vq = [coloring[u * q + j] for j in range(q)], [coloring[v * q + j] for j in range(q)]
            for j in range(q):
                qc.cx(uq[j], vq[j]); qc.x(vq[j])
            qc.mcx(vq, edge_anc[0])
            for j in reversed(range(q)):
                qc.x(vq[j]); qc.cx(uq[j], vq[j])
        return build

    def adder(w, inverse):
        def build():
            qc.x(edge_anc[0])
            (dec_constant if inverse else add_constant)(qc, w, edge_anc[0], list(counter))
            qc.x(edge_anc[0])
        return build

    def reflection():
        qc.x(coloring)
        qc.h(coloring[-1]); qc.mcx(coloring[:-1], coloring[-1]); qc.h(coloring[-1])
        qc.x(coloring)

    block("offset", load_offset)
    for u, v, w in edges:
        block("check", check(u, v)); block("adder", adder(w, False)); block("check", check(u, v))
    block("comparator", lambda: qc.cx(counter[S - 1], phase[0]))
    for u, v, w in reversed(edges):
        block("check", check(u, v)); block("adder", adder(w, True)); block("check", check(u, v))
    block("offset", load_offset)
    block("state_prep", lambda: qc.compose(prep.inverse(), qubits=coloring, inplace=True))
    block("reflection", reflection)
    block("state_prep", lambda: qc.compose(prep, qubits=coloring, inplace=True))
    return qc, prefix, segs, S


def signature(qc, instrs):
    return [(ci.operation.name, tuple(float(p) for p in ci.operation.params), tuple(qc.find_bit(b).index for b in ci.qubits))
            for ci in instrs]


# Inside the iteration no qubit is known to be |0>, so synthesis must not borrow "clean" ancillas from qubits that
# merely look idle in a segment (with the default it does, and MCX segments come out up to ~40 % too shallow).
PM = generate_preset_pass_manager(optimization_level=3, basis_gates=BASIS_GATES, seed_transpiler=SEED,
                                  qubits_initially_zero=False)
METRICS = ("depth", "cx", "T", "T_depth", "rotations")


def cost(qc, fault_tolerant=True):
    t = PM.run(qc)
    out = dict(depth=t.depth(), cx=t.count_ops().get("cx", 0))
    if fault_tolerant:
        out.update(ft_counts(qc, qubits_initially_zero=False))
    return out


def breakdown(N, K, edges):
    T = classical_best_score(N, K, edges)
    qc, prefix, segs, S = iteration_segments(N, K, edges, T)
    ref = create_min_width_oracle(N, K, edges, T, 1)
    body = [ci for ci in ref.data if ci.operation.name != "measure"]
    assert len(body) == len(ref.data) - N * math.ceil(math.log2(K)), "measurements are not only at the end"
    assert signature(qc, qc.data) == signature(ref, body), "rebuilt iteration differs from create_min_width_oracle"
    assert segs[0][1] == prefix and segs[-1][2] == len(qc.data) and all(a[2] == b[1] for a, b in zip(segs, segs[1:]))

    per = {b: dict.fromkeys(METRICS, 0) for b in BLOCKS}
    for name, start, end in segs:
        seg = qc.copy_empty_like()
        for ci in qc.data[start:end]:
            seg.append(ci)
        for m, v in cost(seg).items():
            per[name][m] += v
    it = qc.copy_empty_like()
    for ci in qc.data[prefix:]:
        it.append(ci)
    mcx = qc.copy_empty_like()
    mcx.mcx(qc.qregs[2][:], qc.qregs[3][0])
    return T, S, per, cost(it), cost(mcx)


def mcx_growth(sizes=range(3, 15), spare=8):
    """(S, CX without spare qubits, CX with `spare` idle qubits) for an S-control MCX."""
    out = []
    for S in sizes:
        bare, roomy = QuantumCircuit(S + 1), QuantumCircuit(S + 1 + spare)
        bare.mcx(list(range(S)), S)
        roomy.mcx(list(range(S)), S)
        out.append((S, cost(bare, False)["cx"], cost(roomy, False)["cx"]))
    return out


def t_growth(spare=6):
    """T-count of a c-control MCX (c = 2..13) and of an n-bit controlled incrementer (n = 2..12), with `spare` idle
    qubits available as dirty ancillae, as inside the oracle."""
    mcx, inc = {}, {}
    for c in range(2, 14):
        qc = QuantumCircuit(c + 1 + spare)
        qc.mcx(list(range(c)), c)
        mcx[c] = ft_counts(qc, qubits_initially_zero=False)["T"]
    for m in range(2, 13):
        qc = QuantumCircuit(m + 1 + spare)
        qc.compose(build_incrementor(m), qubits=list(range(m + 1)), inplace=True)
        inc[m] = ft_counts(qc, qubits_initially_zero=False)["T"]
    return mcx, inc


def rows():
    out = []
    for name, N, _, edges in TOPOLOGIES:
        T, S, per, iteration, replaced = breakdown(N, K, edges)
        out.append(dict(name=name, N=N, S=S, per=per, sum={m: sum(v[m] for v in per.values()) for m in METRICS},
                        iteration=iteration, replaced=replaced))
    return out


def facts(rs):
    """Shares are of the serial sum over blocks; "conventional" swaps our offset load and CNOT for the S-control MCX
    of an exact-match comparator."""
    f = []
    for r in rs:
        per, tot = r["per"], r["sum"]
        g = dict(name=r["name"])
        for m in ("depth", "cx", "T"):
            ours = per["offset"][m] + per["comparator"][m]
            g[m] = dict(adder=per["adder"][m] / tot[m], check=per["check"][m] / tot[m],
                        diffuser=(per["state_prep"][m] + per["reflection"][m]) / tot[m], ours=ours,
                        replaced=r["replaced"][m], replaced_share=r["replaced"][m] / (tot[m] - ours + r["replaced"][m]),
                        iteration_over_sum=r["iteration"][m] / tot[m])
        f.append(g)
    return f


def pct(x):
    return f"{100 * x:.0f}"


def n(x):
    return f"{x:,}".replace(",", "{,}")


def table(rs):
    lines = [r"""\begin{table}[!t]
\caption{Cost of each block in one Min Width iteration (oracle and diffuser): depth in the $\{cx, id, rz, sx, x\}$ basis and $T$-count in Clifford$+T$. Blocks are transpiled one by one in execution order and summed; shares in parentheses are of the column Sum, which uses our MSB comparator (the offset load and unload plus the MSB CNOT). Exact-match MCX is the $S$-control MCX that a conventional exact-match comparator applies in its place. No qubit is assumed to be $|0\rangle$ during synthesis. Script: \texttt{block\_breakdown.py}.}
\label{tab:breakdown}
\centering
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lc rrrr r r}
\toprule
Graph & $S$ & Check & Adder & Diffuser & \begin{tabular}[c]{@{}c@{}}MSB\\comparator\end{tabular} & Sum & \begin{tabular}[c]{@{}c@{}}Exact-match\\MCX\end{tabular} \\"""]
    for m, title in (("depth", "Depth"), ("T", "$T$-count")):
        lines.append(f"\\midrule\n\\multicolumn{{8}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for r, f in zip(rs, facts(rs)):
            per, g = r["per"], f[m]
            diffuser = per["state_prep"][m] + per["reflection"][m]
            lines.append(f"{r['name']} & {r['S']} & {n(per['check'][m])} ({pct(g['check'])}\\%) & {n(per['adder'][m])} "
                         f"({pct(g['adder'])}\\%) & {n(diffuser)} ({pct(g['diffuser'])}\\%) & {g['ours']} & {n(r['sum'][m])} & "
                         f"{n(g['replaced'])} \\\\")
    lines.append("\\bottomrule\n\\end{tabular}%\n}\n\\end{table}\n")
    return "\n".join(lines)


def main():
    rs = rows()
    for m in METRICS:
        print(f"[{m}]")
        print(f"{'Graph':<18}{'S':>3}" + "".join(f"{b:>12}" for b in BLOCKS) + f"{'sum':>10}{'iteration':>11}{'replaced':>10}")
        for r in rs:
            print(f"{r['name'].replace('$', ''):<18}{r['S']:>3}" + "".join(f"{r['per'][b][m]:>12}" for b in BLOCKS)
                  + f"{r['sum'][m]:>10}{r['iteration'][m]:>11}{r['replaced'][m]:>10}")
    print("\ndepth, cx: basis cx,id,rz,sx,x, optimization_level 3; T, T_depth, rotations: Clifford+T via ft_resources.py.")
    print("qubits_initially_zero=False everywhere. Block values are sums over the block's segments in execution order;")
    print("'iteration' transpiles the whole iteration at once (gates can then cancel across block boundaries).\n")
    for f in facts(rs):
        print(f"{f['name'].replace('$', ''):<18}" + " | ".join(
            f"{m}: adder {f[m]['adder']:.3f} check {f[m]['check']:.3f} diffuser {f[m]['diffuser']:.3f} ours {f[m]['ours']} "
            f"replaced {f[m]['replaced']} = {f[m]['replaced_share']:.3f} it/sum {f[m]['iteration_over_sum']:.3f}"
            for m in ("depth", "cx", "T")))
    print("\nS-control MCX, CX count: S, no spare qubit, 8 idle (dirty) qubits")
    for S, bare, roomy in mcx_growth():
        print(f"{S:>3}{bare:>7}{roomy:>7}")
    mcx, inc = t_growth()
    print("\nT-count, 6 idle qubits: MCX by controls c | n-bit controlled incrementer")
    print("  c " + " ".join(f"{c:>4}" for c in mcx) + "\n  T " + " ".join(f"{t:>4}" for t in mcx.values()))
    print("  n " + " ".join(f"{m:>4}" for m in inc) + "\n  T " + " ".join(f"{t:>4}" for t in inc.values()))
    if "--table" in sys.argv:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(table(rs))
        print(f"wrote paper/tables/{TABLE.name}")


if __name__ == "__main__":
    main()
