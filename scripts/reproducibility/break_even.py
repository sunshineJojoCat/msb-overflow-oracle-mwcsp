"""Break-even of the threshold test (advisor round 2, Proposition 3): when does the MSB-Overflow comparator beat the
ripple-carry comparator?

Model. Every addition uses a full-width n-bit Cuccaro adder (2n Toffoli gates), and each weight is added once and
subtracted once per Grover iteration. MSB-Overflow: n = S, the test is one CNOT, total 4S|E|. Ripple-carry
comparator: n = S - 1 plus the majority chain and its inverse, 2(S - 1), total 4(S - 1)|E| + 2(S - 1). All other
blocks are shared, so the MSB-Overflow oracle uses 4|E| - 2(S - 1) more Toffoli gates per iteration.

Experiment 1 builds both circuits of Table adders (Ripple-carry adder, columns MSB and Carry) on every instance,
counts Toffoli gates per iteration before transpilation (count at R = 1 minus count at R = 0), and checks the
difference against the formula. MCX gates with more than two controls are counted apart; they must match.

Experiment 2 asks whether the verdict survives narrower adders. The flag can only be set once the running sum reaches
T, so with the edges added from light to heavy the early additions need fewer bits. With P_i the sum of the first i
weights in that order, each addition i gets its own Cuccaro adder of width n_i:
  msb_full    S                          (Table adders, MSB)
  carry_full  S - 1                      (Table adders, Carry)
  msb_skip    S - 1 while P_i < T, S once P_i >= T
  msb_trim    bits(Offset + P_i)
  carry_trim  bits(P_i); the comparator stays S - 1 bits wide
An n_i-bit adder is exact when the register holds at most n_i bits before and after, which each width guarantees.
Every oracle is checked classically on every valid coloring (flag set iff weight >= T, every ancilla returned to 0),
and on the five benchmarks the complete circuit is simulated and must reach Grover's closed-form probability.

Trimmed rule. With d_i = bits(Offset + P_i) - bits(P_i), msb_trim uses 4 sum(d_i) - 2(S - 1) more Toffoli gates than
carry_trim, so it is cheaper exactly when 2 sum(d_i) < S - 1. A small offset makes the d_i small: COUNTEREXAMPLE, a path
with weights 2, 4, 8, 16, 33 (T = 63, Offset = 1), has d = (0, 0, 0, 0, 1), and there msb_trim is the cheaper one.
WIN_EXAMPLE, a star with odd weights 97, 99, 101, has W_max = 297 >= 4^3, so even the full-width sign-bit test wins.

Run: .venv/bin/python scripts/reproducibility/break_even.py [--exp1] [--no-statevector]   writes results/break_even.json
     .venv/bin/python scripts/reproducibility/break_even.py --examples   recomputes only the two single-graph examples
     .venv/bin/python scripts/reproducibility/break_even.py --table   writes paper/tables/break_even.tex from that file
"""
import json
import math
import pathlib
import sys
from collections import Counter
from itertools import accumulate, product

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import CDKMRippleCarryAdder, get_standard_gate_name_mapping

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "baselines"))
from benchmarks import FRUSTRATED, TOPOLOGIES  # noqa: E402
from frustrated_benchmarks import optima  # noqa: E402
from ft_resources import ft_counts  # noqa: E402
from variant_resources import without_measurements  # noqa: E402
from verify_table2 import _create_superposition_subcircuit  # noqa: E402
from weighted_ablation import ablation_oracle, p_optimal, signature  # noqa: E402

K = 3
Q = math.ceil(math.log2(K))
STANDARD = set(get_standard_gate_name_mapping())
VARIANTS = ("msb_full", "carry_full", "msb_skip", "msb_trim", "carry_trim")
RESULTS = HERE.parents[1] / "results" / "break_even.json"
TABLE = HERE.parents[1] / "paper" / "tables" / "break_even.tex"
COUNTEREXAMPLE = ("Path $P_6$", 6, [(0, 1, 2), (1, 2, 4), (2, 3, 8), (3, 4, 16), (4, 5, 33)])
WIN_EXAMPLE = ("Star $S_4$, odd weights", 4, [(0, 1, 97), (0, 2, 99), (0, 3, 101)])


def multi_controlled(qc):
    """Counter keyed by control count of every X gate with two or more controls, after unrolling custom gates."""
    out = Counter()

    def walk(circ):
        for ci in circ.data:
            op = ci.operation
            ctrl = getattr(op, "num_ctrl_qubits", 0)
            if op.name in ("ccx", "mcx") or (op.name.startswith("mcx") and ctrl >= 2):
                out[ctrl] += 1
            elif op.name not in STANDARD and op.definition is not None:
                walk(op.definition)

    walk(qc)
    return out


def per_iteration(build):
    one, zero = multi_controlled(build(1)), multi_controlled(build(0))
    one.subtract(zero)
    return +one


def experiment1():
    rows = []
    for name, N, _, edges in TOPOLOGIES + FRUSTRATED:
        T = optima(N, K, edges)[0]
        S = math.ceil(math.log2(sum(w for *_, w in edges) + 1)) + 1
        msb, carry = (per_iteration(lambda R, c=c: ablation_oracle(N, edges, T, R, "ainit", c, "rc"))
                      for c in ("msb", "carry"))
        big_msb, big_carry = {k: v for k, v in msb.items() if k > 2}, {k: v for k, v in carry.items() if k > 2}
        assert big_msb == big_carry, f"{name}: MCX(>2 controls) differ {big_msb} vs {big_carry}"
        rows.append(dict(graph=name, E=len(edges), S=S, toffoli_msb=msb[2], toffoli_carry=carry[2],
                         diff=msb[2] - carry[2], model=4 * len(edges) - 2 * (S - 1)))
    return rows


def widths(variant, edges, T):
    S_c = math.ceil(math.log2(sum(w for *_, w in edges) + 1))
    S = S_c + 1
    P = list(accumulate(w for *_, w in edges))
    return {"msb_full": [S] * len(P),
            "carry_full": [S_c] * len(P),
            "msb_skip": [S - 1 if p < T else S for p in P],
            "msb_trim": [(2 ** (S - 1) - T + p).bit_length() for p in P],
            "carry_trim": [p.bit_length() for p in P]}[variant]


def build(N, edges, T, R, variant, oracle_only=False):
    """A_init + Cuccaro adders of per-addition width + the variant's comparator, registers laid out as
    weighted_ablation.ablation_oracle(..., "ainit", comparator, "rc"). With full widths and the same edge order it
    reproduces that circuit gate for gate (asserted in main)."""
    msb = variant.startswith("msb")
    n = widths(variant, edges, T)
    S = math.ceil(math.log2(sum(w for *_, w in edges) + 1)) + (1 if msb else 0)
    coloring, edge_anc = QuantumRegister(N * Q, "color"), QuantumRegister(1, "edge_anc")
    wreg, carry = QuantumRegister(S, "weight"), QuantumRegister(1, "carry")
    counter, phase = QuantumRegister(S, "score"), QuantumRegister(1, "phase")
    qc = QuantumCircuit(coloring, edge_anc, wreg, carry, counter, phase, ClassicalRegister(N * Q, "c"))
    adders = {k: CDKMRippleCarryAdder(k, kind="fixed").to_gate() for k in set(n)}

    def add(w, k, sign):
        bits = [wreg[i] for i in range(k) if (w >> i) & 1]
        for b in bits:
            qc.cx(edge_anc[0], b)
        qc.append(adders[k] if sign > 0 else adders[k].inverse(), list(wreg[:k]) + list(counter[:k]) + [carry[0]])
        for b in bits:
            qc.cx(edge_anc[0], b)

    def check(u, v):
        uq, vq = [coloring[u * Q + j] for j in range(Q)], [coloring[v * Q + j] for j in range(Q)]
        for j in range(Q):
            qc.cx(uq[j], vq[j]); qc.x(vq[j])
        qc.mcx(vq, edge_anc[0])
        for j in reversed(range(Q)):
            qc.x(vq[j]); qc.cx(uq[j], vq[j])

    def majority_chain(undo):
        steps = [(carry[0] if i == 0 else wreg[i - 1], counter[i], wreg[i]) for i in range(S)]
        for c, b, a in (reversed(steps) if undo else steps):
            if undo:
                qc.ccx(c, b, a); qc.cx(a, c); qc.cx(a, b)
            else:
                qc.cx(a, b); qc.cx(a, c); qc.ccx(c, b, a)

    offset_bits = [i for i, b in enumerate(reversed(bin(2 ** (S - 1) - T)[2:].zfill(S))) if b == "1"] if msb else []

    def oracle():
        for i in offset_bits:
            qc.x(counter[i])
        for (u, v, w), k in zip(edges, n):
            check(u, v); qc.x(edge_anc[0]); add(w, k, +1); qc.x(edge_anc[0]); check(u, v)
        if msb:
            qc.cx(counter[S - 1], phase[0])
        else:
            const_bits = [wreg[i] for i in range(S) if ((2 ** S - T) >> i) & 1]
            for b in const_bits:
                qc.x(b)
            majority_chain(False)
            qc.cx(wreg[S - 1], phase[0])
            majority_chain(True)
            for b in const_bits:
                qc.x(b)
        for (u, v, w), k in reversed(list(zip(edges, n))):
            check(u, v); qc.x(edge_anc[0]); add(w, k, -1); qc.x(edge_anc[0]); check(u, v)
        for i in offset_bits:
            qc.x(counter[i])

    if oracle_only:
        oracle()
        return qc
    prep = QuantumCircuit(N * Q, name="StatePrep")
    for i in range(N):
        prep.compose(_create_superposition_subcircuit(K, Q), qubits=list(range(i * Q, (i + 1) * Q)), inplace=True)
    qc.compose(prep, qubits=coloring, inplace=True)
    qc.x(phase[0])
    qc.h(phase[0])
    for _ in range(R):
        oracle()
        qc.compose(prep.inverse(), qubits=coloring, inplace=True)
        qc.x(coloring)
        qc.h(coloring[-1]); qc.mcx(coloring[:-1], coloring[-1]); qc.h(coloring[-1])
        qc.x(coloring)
        qc.compose(prep, qubits=coloring, inplace=True)
    qc.measure(coloring, qc.clbits)
    return qc


def classical_gates(qc):
    """The oracle as (controls, target) X gates on qubit indices; it contains only x, cx, ccx/mcx and Cuccaro gates."""
    out = []

    def walk(circ, qmap):
        for ci in circ.data:
            op, qs = ci.operation, [qmap[circ.find_bit(b).index] for b in ci.qubits]
            if op.name in ("x", "cx", "ccx", "mcx") or op.name.startswith("mcx"):
                out.append((qs[:-1], qs[-1]))
            elif op.name == "measure":
                continue
            else:
                assert op.name not in STANDARD and op.definition is not None, f"non-classical gate {op.name}"
                walk(op.definition, qs)

    walk(qc, list(range(qc.num_qubits)))
    return out


def check_oracle(N, edges, T, variant):
    """Run the oracle on every valid coloring: the phase bit flips iff the weight reaches T, the coloring is unchanged
    and every other qubit returns to 0."""
    qc = build(N, edges, T, 0, variant, oracle_only=True)
    gates = [(sum(1 << c for c in cs), t) for cs, t in classical_gates(qc)]
    phase = qc.num_qubits - 1
    for colors in product(range(K), repeat=N):
        state = sum(c << (u * Q) for u, c in enumerate(colors))
        start = state
        for mask, t in gates:
            if state & mask == mask:
                state ^= 1 << t
        weight = sum(w for u, v, w in edges if colors[u] != colors[v])
        if state != start | ((weight >= T) << phase):
            return False
    return True


def toffoli_per_iteration(N, edges, T, variant):
    counts = per_iteration(lambda R: build(N, edges, T, R, variant))
    return counts[2], {k: v for k, v in counts.items() if k > 2}


def model(variant, edges, T):
    """Toffoli gates of the adders and the comparator per iteration: 2n_i per addition, twice, plus 2(S - 1) for the
    majority chain and its inverse."""
    comparator = 2 * widths("carry_full", edges, T)[0] if variant.startswith("carry") else 0
    return 4 * sum(widths(variant, edges, T)) + comparator


def experiment2(statevector=True):
    rows = []
    for name, N, _, edges in TOPOLOGIES + FRUSTRATED:
        bench = name in {t[0] for t in TOPOLOGIES}
        T, opt_w, _ = optima(N, K, edges)
        for R in (1, 2):
            for v, c in (("msb_full", "msb"), ("carry_full", "carry")):
                assert signature(build(N, edges, T, R, v)) == signature(ablation_oracle(N, edges, T, R, "ainit", c, "rc"))
        light = sorted(edges, key=lambda e: e[2])
        theta = math.asin(math.sqrt(len(opt_w) / K ** N))
        R = math.floor(math.pi / 4 * math.sqrt(K ** N / len(opt_w)))
        big_ref = None
        for v in VARIANTS:
            assert check_oracle(N, light, T, v), f"{name} {v}: oracle wrong"
            tof, big = toffoli_per_iteration(N, light, T, v)
            big_ref = big if big_ref is None else big_ref
            assert big == big_ref, f"{name} {v}: MCX(>2 controls) differ"
            qc = build(N, light, T, R, v)
            row = dict(graph=name, variant=v, widths=widths(v, light, T), toffoli=tof,
                       toffoli_model=model(v, light, T) + 4 * len(edges), qubits=qc.num_qubits, R=R,
                       **ft_counts(without_measurements(qc)))
            if statevector and bench:
                row["P"], row["closed_form"] = p_optimal(qc, N, set(opt_w)), math.sin((2 * R + 1) * theta) ** 2
                assert abs(row["P"] - row["closed_form"]) < 1e-6, f"{name} {v}: P {row['P']} != {row['closed_form']}"
            rows.append(row)
            print(f"{name:18} {v:10} n={row['widths']} Toffoli/it={tof:4} (model {row['toffoli_model']:4}) "
                  f"T={row['T']:6} T-depth={row['T_depth']:5} qubits={row['qubits']:2}"
                  + (f" P={row['P']:.4f}" if "P" in row else ""), flush=True)
    return rows


def trimmed_rule(edges, T):
    """(sum of d_i, S - 1): msb_trim is cheaper than carry_trim exactly when 2 * sum(d_i) < S - 1."""
    d = sum(widths("msb_trim", edges, T)) - sum(widths("carry_trim", edges, T))
    return d, widths("carry_full", edges, T)[0]


def counterexample():
    name, N, edges = COUNTEREXAMPLE
    T = optima(N, K, edges)[0]
    out = dict(graph=name, weights=[w for *_, w in edges], T=T, offset=2 ** widths("carry_full", edges, T)[0] - T)
    for v in ("carry_full", "msb_skip", "msb_trim", "carry_trim"):
        assert check_oracle(N, edges, T, v), f"counterexample {v}: oracle wrong"
        out[v] = dict(widths=widths(v, edges, T), toffoli=toffoli_per_iteration(N, edges, T, v)[0],
                      toffoli_model=model(v, edges, T) + 4 * len(edges))
    out["sum_d"], out["S_minus_1"] = trimmed_rule(edges, T)
    return out


def win_example():
    """A graph with W_max >= 4^|E|, where Proposition 3 says the full-width sign-bit test is the cheaper one."""
    name, N, edges = WIN_EXAMPLE
    T = optima(N, K, edges)[0]
    out = dict(graph=name, weights=[w for *_, w in edges], E=len(edges), W=sum(w for *_, w in edges), T=T)
    for v in ("msb_full", "carry_full"):
        assert check_oracle(N, edges, T, v), f"win example {v}: oracle wrong"
        out[v] = toffoli_per_iteration(N, edges, T, v)[0]
    out["S_minus_1"] = widths("carry_full", edges, T)[0]
    return out


def by_graph(exp2):
    g = {}
    for r in exp2:
        g.setdefault(r["graph"], {})[r["variant"]] = r
    return g


def pct_range(xs):
    return round(min(xs)), round(max(xs))


def facts(data):
    exp1, g = data["experiment1"], by_graph(data["experiment2"])
    k = {n: sum(a > b for a, b in zip(v["msb_skip"]["widths"], v["carry_full"]["widths"])) for n, v in g.items()}
    less = lambda a, b, key: all(v[a][key] < v[b][key] for v in g.values())  # noqa: E731
    with_p = [r for r in data["experiment2"] if "P" in r]
    light = {name: (sorted(edges, key=lambda e: e[2]), optima(N, K, edges)[0])
             for name, N, _, edges in TOPOLOGIES + FRUSTRATED}
    rule = {name: trimmed_rule(*light[name]) for name in g}
    ce, we = data["counterexample"], data["win_example"]
    return dict(
        instances=len(g),
        exp1_exact=all(r["diff"] == r["model"] for r in exp1),
        full_msb_costlier_all=all(2 * r["E"] > r["S"] - 1 for r in exp1) and all(r["diff"] > 0 for r in exp1),
        toffoli_equals_model=all(r["toffoli"] == r["toffoli_model"] for r in data["experiment2"]),
        k=sorted(set(k.values())),
        skip_beats_full_carry=less("msb_skip", "carry_full", "toffoli") and less("msb_skip", "carry_full", "T"),
        skip_saving=(min(v["carry_full"]["toffoli"] - v["msb_skip"]["toffoli"] for v in g.values()),
                     max(v["carry_full"]["toffoli"] - v["msb_skip"]["toffoli"] for v in g.values())),
        trim_carry_beats_trim_msb=all(less("carry_trim", "msb_trim", key) for key in ("toffoli", "T", "T_depth")),
        trim_T_pct=pct_range([100 * (1 - v["carry_trim"]["T"] / v["msb_trim"]["T"]) for v in g.values()]),
        trim_Tdepth_pct=pct_range([100 * (1 - v["carry_trim"]["T_depth"] / v["msb_trim"]["T_depth"]) for v in g.values()]),
        trim_keeps_qubits=all(v["msb_trim"]["qubits"] == v["msb_full"]["qubits"] == v["msb_skip"]["qubits"]
                              and v["carry_trim"]["qubits"] == v["carry_full"]["qubits"] for v in g.values()),
        statevector_circuits=len(with_p),
        statevector_exact=all(abs(r["P"] - r["closed_form"]) < 1e-6 for r in with_p),
        trimmed_rule_exact=all(v["msb_trim"]["toffoli"] - v["carry_trim"]["toffoli"] == 4 * rule[n][0] - 2 * rule[n][1]
                               for n, v in g.items()),
        trimmed_rule_says_carry_all=all(2 * d >= s1 for d, s1 in rule.values()),
        counterexample=dict(weights=ce["weights"], T=ce["T"], offset=ce["offset"], sum_d=ce["sum_d"],
                            S_minus_1=ce["S_minus_1"], msb_trim=ce["msb_trim"]["toffoli"],
                            carry_trim=ce["carry_trim"]["toffoli"],
                            model_exact=all(ce[v]["toffoli"] == ce[v]["toffoli_model"]
                                            for v in ("carry_full", "msb_skip", "msb_trim", "carry_trim")),
                            msb_trim_wins=ce["msb_trim"]["toffoli"] < ce["carry_trim"]["toffoli"]
                            and 2 * ce["sum_d"] < ce["S_minus_1"]),
        win_example=dict(weights=we["weights"], W=we["W"], E=we["E"], msb=we["msb_full"], carry=we["carry_full"],
                         all_odd=all(w % 2 for w in we["weights"]),
                         proposition_says_msb=we["W"] >= 4 ** we["E"] and 2 * we["E"] < we["S_minus_1"],
                         exact=we["msb_full"] - we["carry_full"] == 4 * we["E"] - 2 * we["S_minus_1"],
                         msb_wins=we["msb_full"] < we["carry_full"]),
    )


HEAD = ("MSB", "Carry", "MSB skip", "MSB trim", "Carry trim")


def n(x):
    return f"{x:,}".replace(",", "{,}")


def table(data):
    rows = []
    for name, v in by_graph(data["experiment2"]).items():
        e1 = next(r for r in data["experiment1"] if r["graph"] == name)
        rows.append(f"{name} & {e1['E']} & {e1['S']} & " + " & ".join(n(v[x]["toffoli"]) for x in VARIANTS) + " & "
                    + " & ".join(n(v[x]["T"]) for x in VARIANTS) + " \\\\")
    head = " & ".join(HEAD)
    return rf"""\begin{{table*}}[!t]
\caption{{Proposition~\ref{{prop:break_even}} on the circuits. All ten columns use $\mathcal{{A}}_\mathrm{{init}}$, Cuccaro's adder and the edges added from light to heavy, and differ only in the threshold test and the width $n_i$ of addition $i$. MSB: our comparator, $n_i = S$. Carry: the ripple-carry comparator, $n_i = S - 1$. MSB skip: our comparator with $n_i = S - 1$ while the prefix sum $P_i = w_1 + \dots + w_i$ is below $T$. MSB trim and Carry trim: each $n_i$ cut to the bits of $\mathrm{{Offset}} + P_i$ and of $P_i$, the largest values the register can hold after addition $i$. Toffoli gates are counted per Grover iteration before transpilation and include the $4|E|$ gates of the collision checks, which Proposition~\ref{{prop:break_even}} omits because they are the same in every design; the multi-controlled X of the diffuser, also the same, is not counted. $T$ gates are counted for one complete run at the optimal $R$. The MSB and Carry columns are the ripple-carry circuits of Table~\ref{{tab:adders}} with the edges reordered, so their $T$-counts differ slightly from that table, which also divides by $P$. Every oracle sets the flag exactly when $\sigma \ge T$ and returns all ancillae to $|0\rangle$ on every valid coloring, and the ${facts(data)['statevector_circuits']}$ circuits of the five benchmarks reach Grover's closed-form probability. Script: \texttt{{break\_even.py}}.}}
\label{{tab:break_even}}
\centering
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{l rr rrrrr rrrrr}}
\toprule
& & & \multicolumn{{5}}{{c}}{{Toffoli gates per iteration}} & \multicolumn{{5}}{{c}}{{$T$-count of the complete run}} \\
\cmidrule(lr){{4-8}} \cmidrule(lr){{9-13}}
Graph & $|E|$ & $S$ & {head} & {head} \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"


def main():
    if "--table" in sys.argv:
        data = json.loads(RESULTS.read_text())
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(table(data))
        for k, v in facts(data).items():
            print(f"{k}: {v}")
        print(f"wrote {TABLE.relative_to(HERE.parents[1])}")
        return
    print(f"{'Graph':18} {'|E|':>3} {'S':>2} {'Toff MSB':>8} {'Toff Carry':>10} {'diff':>5} {'4|E|-2(S-1)':>11}")
    exp1 = experiment1()
    for r in exp1:
        print(f"{r['graph']:18} {r['E']:3} {r['S']:2} {r['toffoli_msb']:8} {r['toffoli_carry']:10} {r['diff']:5} "
              f"{r['model']:11}{'' if r['diff'] == r['model'] else '  MISMATCH'}")
    assert all(r["diff"] == r["model"] for r in exp1), "FORMULA MISMATCH"
    print("Experiment 1: formula matches every instance\n")
    if "--exp1" in sys.argv:
        return
    if "--examples" in sys.argv:
        data = json.loads(RESULTS.read_text())
        data["counterexample"], data["win_example"] = counterexample(), win_example()
        RESULTS.write_text(json.dumps(data, indent=1))
        print(data["counterexample"], data["win_example"], sep="\n")
        return
    exp2 = experiment2(statevector="--no-statevector" not in sys.argv)
    RESULTS.write_text(json.dumps(dict(experiment1=exp1, experiment2=exp2, counterexample=counterexample(),
                                       win_example=win_example()), indent=1))
    print(f"wrote {RESULTS.relative_to(HERE.parents[1])}")


if __name__ == "__main__":
    main()
