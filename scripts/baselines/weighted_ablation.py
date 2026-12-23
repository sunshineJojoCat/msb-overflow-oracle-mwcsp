"""Weighted baselines for R2-10 / R1-M2: a 2 x 2 ablation of our two changes on the same weighted Min Width oracle.

  init:       "ainit"    Shukla-Vedula A_init over the K^N valid colorings (ours)
              "hadamard" H on every color qubit, as Belletti; per-node flags mark colors c < K, and the phase
                         marking requires every flag (phantom colorings are never marked)
  comparator: "msb"      Offset load + one CNOT from the MSB (ours); the score register has S bits
              "geq"      conventional range test score >= T: Qiskit's IntegerComparatorGate on the S - 1-bit score
                         register, onto the phase ancilla (with H init: onto a flag that is ANDed with the node flags)
              "exact"    exact match score == T: X gates on the 0-bits of T and one MCX on the score register (plus the
                         node flags); valid only when T is the optimum
              "geq" and "exact" need no overflow bit, so their score register has S - 1 bits and every adder is one
              bit narrower

Everything else (single edge ancilla, collision checks, incrementer adder, uncompute order, diffuser built from the
init) is shared, and ("ainit", "msb") reproduces create_min_width_oracle gate for gate (asserted). "hadamard" +
"exact" is a weighted Belletti-style oracle (advisor A5: Belletti + our adder + a conventional comparator). With
T = the optimum, score == T and score >= T mark the same colorings, so all four solve the same problem.

For each benchmark and variant: qubits, the resources of one complete run with the optimal R for its search space
(K^N for A_init, 2^(Nq) for H), and the exact noise-free probability of an optimal coloring, checked against
sin^2((2R+1) theta).

Run: .venv/bin/python scripts/baselines/weighted_ablation.py [--table]   (--table writes paper/tables/ablation.tex)
"""
import math
import pathlib
import sys

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import CDKMRippleCarryAdder, IntegerComparatorGate
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reproducibility"))
from frustrated_benchmarks import optima  # noqa: E402
from ft_resources import ft_counts  # noqa: E402
from variant_resources import without_measurements  # noqa: E402
from verify_table2 import (BASIS_GATES, SEED, TOPOLOGIES, _create_superposition_subcircuit, add_constant,  # noqa: E402
                           create_min_width_oracle, dec_constant)

K = 3
SIM = AerSimulator(method="statevector")
TABLE = HERE.parents[1] / "paper" / "tables" / "ablation.tex"
VARIANTS = (("ainit", "msb"), ("ainit", "geq"), ("ainit", "exact"), ("hadamard", "msb"), ("hadamard", "geq"),
            ("hadamard", "exact"))
LABEL = {("ainit", "msb"): "Ours (MSB-Overflow MW)", ("ainit", "exact"): "Exact-match comparator",
         ("hadamard", "msb"): "Hadamard init + checkers", ("hadamard", "exact"): "Weighted Belletti-style"}


def ablation_oracle(N, edges, T, R, init, comparator, adder="inc"):
    """adder: "inc" adds w with one controlled incrementer per set bit of w (ours, Theta(S^2) gates per addition);
    "rc" loads w into an S-qubit register with CNOTs from the edge flag and adds it with Cuccaro's ripple-carry adder
    (Qiskit's CDKMRippleCarryAdder, kind="fixed": addition modulo 2^S, O(S) Toffoli gates), at the price of S + 1
    more qubits."""
    q = math.ceil(math.log2(K))
    W = sum(w for *_, w in edges)
    S = math.ceil(math.log2(W + 1)) + (1 if comparator == "msb" else 0)
    coloring, edge_anc = QuantumRegister(N * q, "color"), QuantumRegister(1, "edge_anc")
    counter, phase = QuantumRegister(S, "score"), QuantumRegister(1, "phase")
    regs = [coloring, edge_anc, counter, phase]
    if adder == "rc" or comparator == "carry":
        wreg, carry = QuantumRegister(S, "weight"), QuantumRegister(1, "carry")
        regs[2:2] = [wreg, carry]
        rc = CDKMRippleCarryAdder(S, kind="fixed").to_gate()
    if init == "hadamard":
        node = QuantumRegister(N, "nodev")
        regs.insert(1, node)
        if comparator == "geq":
            flag = QuantumRegister(1, "cmp")
            regs.insert(-1, flag)
    qc = QuantumCircuit(*regs, ClassicalRegister(N * q, "c"))

    prep = QuantumCircuit(N * q, name="StatePrep")
    if init == "ainit":
        for i in range(N):
            prep.compose(_create_superposition_subcircuit(K, q), qubits=list(range(i * q, (i + 1) * q)), inplace=True)
    else:
        prep.h(range(N * q))

    def flags(undo):
        for i in range(N):
            qs = [coloring[i * q + j] for j in range(q)]
            if not undo:
                qc.x(node[i])
            qc.mcx(qs, node[i])
            if undo:
                qc.x(node[i])

    def add(w, sign):
        if adder == "inc":
            (add_constant if sign > 0 else dec_constant)(qc, w, edge_anc[0], list(counter))
            return
        bits = [wreg[i] for i in range(S) if (w >> i) & 1]
        for b in bits:
            qc.cx(edge_anc[0], b)
        qc.append(rc if sign > 0 else rc.inverse(), list(wreg) + list(counter) + [carry[0]])
        for b in bits:
            qc.cx(edge_anc[0], b)

    def majority_chain(undo):
        """Cuccaro's MAJ chain on (carry, score, weight): afterwards weight[S-1] holds the carry-out of score + weight."""
        steps = [(carry[0] if i == 0 else wreg[i - 1], counter[i], wreg[i]) for i in range(S)]
        for c, b, a in (reversed(steps) if undo else steps):
            if undo:
                qc.ccx(c, b, a); qc.cx(a, c); qc.cx(a, b)
            else:
                qc.cx(a, b); qc.cx(a, c); qc.ccx(c, b, a)

    def check(u, v):
        uq, vq = [coloring[u * q + j] for j in range(q)], [coloring[v * q + j] for j in range(q)]
        for j in range(q):
            qc.cx(uq[j], vq[j]); qc.x(vq[j])
        qc.mcx(vq, edge_anc[0])
        for j in reversed(range(q)):
            qc.x(vq[j]); qc.cx(uq[j], vq[j])

    offset_bits = [i for i, b in enumerate(reversed(bin(2 ** (S - 1) - T)[2:].zfill(S))) if b == "1"]
    zero_bits = [i for i, b in enumerate(reversed(bin(T)[2:].zfill(S))) if b == "0"]

    qc.compose(prep, qubits=coloring, inplace=True)
    qc.x(phase[0])
    qc.h(phase[0])
    for _ in range(R):
        if init == "hadamard":
            flags(False)
        if comparator == "msb":
            for i in offset_bits:
                qc.x(counter[i])
        for u, v, w in edges:
            check(u, v); qc.x(edge_anc[0]); add(w, +1); qc.x(edge_anc[0]); check(u, v)
        extra = list(node) if init == "hadamard" else []
        if comparator == "msb":
            if extra:
                qc.mcx([counter[S - 1]] + extra, phase[0])
            else:
                qc.cx(counter[S - 1], phase[0])
        elif comparator == "carry":
            const_bits = [wreg[i] for i in range(S) if ((2 ** S - T) >> i) & 1]
            for b in const_bits:
                qc.x(b)
            majority_chain(False)
            if extra:
                qc.mcx([wreg[S - 1]] + extra, phase[0])
            else:
                qc.cx(wreg[S - 1], phase[0])
            majority_chain(True)
            for b in const_bits:
                qc.x(b)
        elif comparator == "geq":
            if extra:
                qc.append(IntegerComparatorGate(S, T, geq=True), list(counter) + [flag[0]])
                qc.mcx([flag[0]] + extra, phase[0])
                qc.append(IntegerComparatorGate(S, T, geq=True).inverse(), list(counter) + [flag[0]])
            else:
                qc.append(IntegerComparatorGate(S, T, geq=True), list(counter) + [phase[0]])
        else:
            for i in zero_bits:
                qc.x(counter[i])
            qc.mcx(list(counter) + extra, phase[0])
            for i in zero_bits:
                qc.x(counter[i])
        for u, v, w in reversed(edges):
            check(u, v); qc.x(edge_anc[0]); add(w, -1); qc.x(edge_anc[0]); check(u, v)
        if comparator == "msb":
            for i in offset_bits:
                qc.x(counter[i])
        if init == "hadamard":
            flags(True)
        qc.compose(prep.inverse(), qubits=coloring, inplace=True)
        qc.x(coloring)
        qc.h(coloring[-1]); qc.mcx(coloring[:-1], coloring[-1]); qc.h(coloring[-1])
        qc.x(coloring)
        qc.compose(prep, qubits=coloring, inplace=True)
    qc.measure(coloring, qc.clbits)
    return qc


def recommended_oracle(N, edges, T, R):
    """The design Section V-E recommends: A_init with the ripple-carry comparator and whichever adder gives that
    circuit fewer T gates. Returns (circuit, adder)."""
    built = {a: ablation_oracle(N, edges, T, R, "ainit", "carry", a) for a in ("inc", "rc")}
    adder = min(built, key=lambda a: ft_counts(without_measurements(built[a]))["T"])
    return built[adder], adder


def signature(qc):
    return [(ci.operation.name, tuple(float(p) for p in ci.operation.params), tuple(qc.find_bit(b).index for b in ci.qubits))
            for ci in qc.data]


def p_optimal(qc, N, opt_set):
    q = math.ceil(math.log2(K))
    body = without_measurements(qc)
    body.save_statevector()
    sv = SIM.run(transpile(body, SIM, optimization_level=1, seed_transpiler=SEED)).result().get_statevector()
    probs = Statevector(sv).probabilities(qargs=list(range(N * q)))
    mask = (1 << q) - 1
    return sum(p for idx, p in enumerate(probs) if tuple((idx >> (u * q)) & mask for u in range(N)) in opt_set)


def evaluate(name, N, edges, variants=VARIANTS, adder="inc"):
    T, opt_w, _ = optima(N, K, edges)
    for R in (1, 2):
        mine = ablation_oracle(N, edges, T, R, "ainit", "msb")
        assert signature(mine) == signature(create_min_width_oracle(N, K, edges, T, R)), "ainit+msb != Min Width oracle"
    out = []
    for v in variants:
        init, comp, add = (*v, adder) if len(v) == 2 else v
        space = K ** N if init == "ainit" else 2 ** (N * math.ceil(math.log2(K)))
        theta = math.asin(math.sqrt(len(opt_w) / space))
        R = math.floor(math.pi / 4 * math.sqrt(space / len(opt_w)))
        qc = ablation_oracle(N, edges, T, R, init, comp, add)
        t = transpile(qc, basis_gates=BASIS_GATES, optimization_level=3, seed_transpiler=SEED)
        P = p_optimal(qc, N, set(opt_w))
        out.append(dict(graph=name, init=init, comparator=comp, adder=add, qubits=qc.num_qubits, R=R, P=P,
                        closed_form=math.sin((2 * R + 1) * theta) ** 2, depth=t.depth(), cx=t.count_ops().get("cx", 0),
                        **ft_counts(without_measurements(qc))))
    return out


def rows():
    return [r for name, N, _, edges in TOPOLOGIES for r in evaluate(name, N, edges)]


# Second experiment (pre-submission review): is the verdict on the comparator an artifact of the quadratic incrementer
# adder? Every comparator with A_init, under both adders. "carry" is the ripple-carry comparator of Section III-C: the
# constant 2^(S-1) - T is loaded into the weight register with X gates and Cuccaro's MAJ chain computes the carry-out of
# score + constant, which is 1 exactly when score >= T; it needs the S - 1 + 1 qubits of a weight register and a carry.
ADDER_COLS = tuple((add, comp) for add in ("inc", "rc") for comp in ("msb", "geq", "carry", "exact"))


def adder_rows():
    return [r for name, N, _, edges in TOPOLOGIES
            for r in evaluate(name, N, edges, tuple(("ainit", comp, add) for add, comp in ADDER_COLS))]


def facts(rs):
    """Ratios to ours (A_init + MSB) per graph. Within one init the three comparators reach the same P, so T-count
    ratios equal T-count-per-success ratios."""
    by = {(r["graph"], r["init"], r["comparator"]): r for r in rs}
    graphs = list(dict.fromkeys(r["graph"] for r in rs))
    per = lambda r: r["T"] / r["P"]
    ratio = {v: {g: per(by[(g, *v)]) / per(by[(g, "ainit", "msb")]) for g in graphs} for v in VARIANTS[1:]}
    rng = lambda d: (min(d.values()), max(d.values()))
    belletti_style = {g: min(ratio[("hadamard", "geq")][g], ratio[("hadamard", "exact")][g]) for g in graphs}
    return dict(
        hadamard_msb=rng(ratio[("hadamard", "msb")]),
        geq=rng(ratio[("ainit", "geq")]), geq_cheaper=[g for g in graphs if ratio[("ainit", "geq")][g] < 1],
        exact=rng(ratio[("ainit", "exact")]), exact_cheaper=[g for g in graphs if ratio[("ainit", "exact")][g] < 1],
        belletti_style=(min(belletti_style.values()), max(max(ratio[("hadamard", "geq")].values()), max(ratio[("hadamard", "exact")].values()))),
        R_ainit=(min(r["R"] for r in rs if r["init"] == "ainit"), max(r["R"] for r in rs if r["init"] == "ainit")),
        R_hadamard=(min(r["R"] for r in rs if r["init"] == "hadamard"), max(r["R"] for r in rs if r["init"] == "hadamard")),
        fewer_qubits=sorted({by[(g, "ainit", "msb")]["qubits"] - by[(g, "ainit", c)]["qubits"] for g in graphs for c in ("geq", "exact")}),
        circuits=len(rs), max_closed_form_dev=max(abs(r["P"] - r["closed_form"]) for r in rs))


def adder_facts(rs):
    by = {(r["graph"], r["adder"], r["comparator"]): r for r in rs}
    graphs = list(dict.fromkeys(r["graph"] for r in rs))
    per = lambda g, a, c: by[(g, a, c)]["T"] / by[(g, a, c)]["P"]
    rng = lambda xs: (min(xs), max(xs))
    q = lambda g, a, c: by[(g, a, c)]["qubits"]
    return dict(
        circuits=len(rs), max_closed_form_dev=max(abs(r["P"] - r["closed_form"]) for r in rs),
        rotations_equal=all(len({by[(g, a, c)]["rotations"] for a, c in ADDER_COLS}) == 1 for g in graphs),
        rc_gain_msb=rng([per(g, "inc", "msb") / per(g, "rc", "msb") for g in graphs]),
        rc_extra_qubits_msb=rng([q(g, "rc", "msb") - q(g, "inc", "msb") for g in graphs]),
        rc_gain_graphs=[g for g in graphs if per(g, "rc", "msb") < per(g, "inc", "msb")],
        msb_vs_geq_rc=rng([per(g, "rc", "geq") / per(g, "rc", "msb") for g in graphs]),
        msb_beats_geq_rc=[g for g in graphs if per(g, "rc", "msb") < per(g, "rc", "geq")],
        carry_vs_msb_inc=rng([per(g, "inc", "msb") / per(g, "inc", "carry") for g in graphs]),
        carry_extra_qubits_inc=rng([q(g, "inc", "carry") - q(g, "inc", "msb") for g in graphs]),
        carry_vs_msb_rc=rng([per(g, "rc", "msb") / per(g, "rc", "carry") for g in graphs]),
        carry_beats_msb_rc=[g for g in graphs if per(g, "rc", "carry") < per(g, "rc", "msb")],
        msb_minus_carry_qubits_rc=sorted({q(g, "rc", "msb") - q(g, "rc", "carry") for g in graphs}),
        cheapest_range_test={g: min(((a, c) for a, c in ADDER_COLS if c != "exact"), key=lambda v: per(g, *v)) for g in graphs},
        ours_over_cheapest=rng([per(g, "inc", "msb") / min(per(g, a, c) for a, c in ADDER_COLS if c != "exact") for g in graphs]),
        cheapest_extra_qubits=rng([q(g, *min(((a, c) for a, c in ADDER_COLS if c != "exact"), key=lambda v: per(g, *v)))
                                   - q(g, "inc", "msb") for g in graphs]),
        cheapest_comparator=sorted({min(((a, c) for a, c in ADDER_COLS if c != "exact"), key=lambda v: per(g, *v))[1] for g in graphs}),
        fewest_qubits_range_test={g: sorted({c for a, c in ADDER_COLS if c != "exact"
                                             and q(g, a, c) == min(q(g, a2, c2) for a2, c2 in ADDER_COLS if c2 != "exact")})
                                  for g in graphs},
    )


ADDER_TABLE = HERE.parents[1] / "paper" / "tables" / "adders.tex"
CMP_HEAD = {"msb": "MSB", "geq": "$\\ge T$", "carry": "Carry", "exact": "$= T$"}


def adder_table(rs):
    by = {(r["graph"], r["adder"], r["comparator"]): r for r in rs}
    graphs = list(dict.fromkeys(r["graph"] for r in rs))
    head = " & ".join(CMP_HEAD[c] for _, c in ADDER_COLS)
    lines = [r"""\begin{table*}[!t]
\caption{The comparator under two adders, all with $\mathcal{A}_\mathrm{init}$. Incrementer: our adder, one controlled incrementer per set bit of $w$ (Eq.~\eqref{eq:adder_cost}). Ripple-carry: $w$ is loaded into an extra register by CNOTs from the edge flag and added with Cuccaro's adder~\cite{cuccaro2004} (Qiskit's \texttt{CDKMRippleCarryAdder}), which costs $\mathcal{O}(S)$ Toffoli gates and $S + 1$ more qubits. Comparators: ours (MSB, $S$-bit score); Qiskit's \texttt{IntegerComparatorGate} ($\ge T$); a ripple-carry comparator (Carry) that loads $2^{S-1} - T$ into a constant register and reads the carry-out of Cuccaro's majority chain; and the exact match ($= T$), valid only when $T$ is the optimum. The last three use an $(S-1)$-bit score. Each circuit is one complete run at the optimal $R$; $P$ equals Grover's closed form in all $40$. Script: \texttt{weighted\_ablation.py}.}
\label{tab:adders}
\centering
\setlength{\tabcolsep}{4pt}
\begin{tabular}{l rrrr rrrr}
\toprule
& \multicolumn{4}{c}{Incrementer adder (ours)} & \multicolumn{4}{c}{Ripple-carry adder} \\
\cmidrule(lr){2-5} \cmidrule(lr){6-9}
Graph & """ + head + r" \\"]
    for title, cell in (("$T$-count per optimal sample ($T$-count$/P$)", lambda r: n(round(r["T"] / r["P"]))),
                        ("$T$-depth of the complete run", lambda r: n(r["T_depth"])),
                        ("Qubits", lambda r: str(r["qubits"]))):
        lines.append(f"\\midrule\n\\multicolumn{{9}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for g in graphs:
            lines.append(f"{g} & " + " & ".join(cell(by[(g, *v)]) for v in ADDER_COLS) + " \\\\")
    lines.append("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    return "\n".join(lines)


def n(x):
    return f"{x:,}".replace(",", "{,}")


COLS = (("ainit", "msb"), ("ainit", "geq"), ("ainit", "exact"), ("hadamard", "msb"), ("hadamard", "geq"), ("hadamard", "exact"))


def table(rs):
    by = {(r["graph"], r["init"], r["comparator"]): r for r in rs}
    graphs = list(dict.fromkeys(r["graph"] for r in rs))
    lines = [r"""\begin{table*}[!t]
\caption{Ablation of our two changes on the same weighted Min Width oracle (same collision checks, incrementer adder and uncompute order). Init: $\mathcal{A}_\mathrm{init}$ over the $K^N$ valid colorings, or Hadamard on all $2^{Nq}$ basis states with per-node validity flags (Belletti's construction). Comparator: ours (MSB overflow and one CNOT, $S$-bit score); a range test $\sigma \ge T$ (Qiskit's \texttt{IntegerComparatorGate}, $S-1$ bits), which does the same job; or an exact match $\sigma = T$ ($S-1$ bits), valid only when $T$ is the optimum. Each circuit is one complete run with the optimal $R$ for its search space; $P$ is the exact probability of an optimal coloring, equal to Grover's closed form in all $30$ circuits. Script: \texttt{weighted\_ablation.py}.}
\label{tab:ablation}
\centering
\setlength{\tabcolsep}{5pt}
\begin{tabular}{l rrr rrr}
\toprule
& \multicolumn{3}{c}{$\mathcal{A}_\mathrm{init}$} & \multicolumn{3}{c}{Hadamard $+$ validity flags} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-7}
Graph & Ours (MSB) & $\ge T$ & $= T$ & MSB & $\ge T$ & $= T$ \\"""]
    for title, cell in (("$T$-count per optimal sample ($T$-count$/P$)", lambda r: n(round(r["T"] / r["P"]))),
                        ("Depth of the complete run", lambda r: n(r["depth"])),
                        ("Qubits ($R$)", lambda r: f"{r['qubits']} ({r['R']})")):
        lines.append(f"\\midrule\n\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for g in graphs:
            lines.append(f"{g} & " + " & ".join(cell(by[(g, *v)]) for v in COLS) + " \\\\")
    lines.append("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    return "\n".join(lines)


def main():
    rs = rows()
    print(f"{'Graph':<18}{'init':<10}{'comp':<7}{'Q':>4}{'R':>3}{'P':>8}{'theory':>8}{'depth':>7}{'CX':>7}{'T':>7}{'Tdepth':>8}{'T/P':>8}")
    for r in rs:
        print(f"{r['graph'].replace('$', ''):<18}{r['init']:<10}{r['comparator']:<7}{r['qubits']:>4}{r['R']:>3}{r['P']:>8.4f}"
              f"{r['closed_form']:>8.4f}{r['depth']:>7}{r['cx']:>7}{r['T']:>7}{r['T_depth']:>8}{r['T'] / r['P']:>8.0f}")
    for k, v in facts(rs).items():
        print(k, v)
    ars = adder_rows()
    print()
    print(f"{'Graph':<18}{'adder':<7}{'comp':<7}{'Q':>4}{'R':>3}{'P':>8}{'theory':>8}{'depth':>7}{'T':>7}{'Tdepth':>8}{'T/P':>8}")
    for r in ars:
        print(f"{r['graph'].replace('$', ''):<18}{r['adder']:<7}{r['comparator']:<7}{r['qubits']:>4}{r['R']:>3}{r['P']:>8.4f}"
              f"{r['closed_form']:>8.4f}{r['depth']:>7}{r['T']:>7}{r['T_depth']:>8}{r['T'] / r['P']:>8.0f}")
    for k, v in adder_facts(ars).items():
        print(k, v)
    if "--table" in sys.argv:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(table(rs))
        ADDER_TABLE.write_text(adder_table(ars))
        print(f"wrote paper/tables/{TABLE.name} and {ADDER_TABLE.name}")


if __name__ == "__main__":
    main()
