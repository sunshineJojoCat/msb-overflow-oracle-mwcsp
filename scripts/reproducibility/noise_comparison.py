"""Every method under the same gate-depolarizing noise model (Table tab:noisy; R2-11).

Noise: noisy_simulation.build_noise_model (depolarizing parameter 5e-3 on cx and 2e-4 on sx/x, i.e. average gate errors
3.75e-3 and 1e-4, scaled by 0.25, 1, 4; gate errors only).
Each method runs at its own optimum: Grover oracles at the optimal R for their search space, QAOA with the best
p = 7 angles of qaoa_comparison.json. Success = the probability of a weighted optimum (weighted methods) or of a
proper coloring (Belletti's unweighted oracle and the Unweighted CSP Oracle). Scale 0 is the exact statevector
probability; noisy scales are sampled with 1024 shots (standard error <= 0.016) and fixed seeds.
Device model (--device): a second, independent noise model built from the median calibration of ibm_torino (IBM Heron r1,
backend_version 1.0.54, last_update 2025-02-26) as shipped in qiskit-ibm-runtime's fake_provider (props_torino.json at
commit 7a99d12423c21a34253342db5a3faf63ab0f8b6e, sha256 116c5692...0b11): depolarizing channels whose average gate
error is the median CZ error 4.08e-3 plus two single-qubit errors (4.62e-3) on cx and 2.711e-4 on sx/x, asymmetric readout error P(1|0) = 0.02002, P(0|1) = 0.02295, and thermal relaxation (T1 = 185 us,
T2 = 140.9 us) on every idle period of the ALAP-scheduled circuit (sx/x 32 ns, cx = one 68 ns CZ plus two 32 ns
single-qubit layers = 132 ns, measure 1560 ns, rz virtual). Gate errors already include decoherence during the gate,
so relaxation is added on idle periods only. Same circuits as above (all-to-all, no routing).

Weighted Belletti-style circuits on Diag Square, P5 and K4 (13k-29k layers on 20-23 qubits) are skipped: one noisy
point would take hours; their noise-free cost is in the ablation table.

Run: .venv/bin/python scripts/reproducibility/noise_comparison.py            (writes results/noise_comparison.json)
     .venv/bin/python scripts/reproducibility/noise_comparison.py --device   (adds the device-model point to each row)
     .venv/bin/python scripts/reproducibility/noise_comparison.py --table    (table from the JSON)
"""
import json
import math
import pathlib
import sys

import numpy as np
from qiskit import transpile
from qiskit.circuit import Delay
from qiskit.quantum_info import Statevector
from qiskit.transpiler import InstructionDurations, Layout, PassManager
from qiskit.transpiler.passes import ALAPScheduleAnalysis, ApplyLayout, PadDelay, SetLayout
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from qiskit_aer.noise.passes import RelaxationNoisePass

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "baselines"))
sys.path.insert(0, str(HERE.parent))
from belletti_baseline import belletti_oracle  # noqa: E402
from belletti_vs_state_prep import belletti_with_our_state_prep  # noqa: E402
from frustrated_benchmarks import optima  # noqa: E402
from noisy_simulation import build_noise_model  # noqa: E402
from qaoa_models import Instance, circuit_xy  # noqa: E402
from verify_table2 import BASIS_GATES, SEED, TOPOLOGIES  # noqa: E402
from weighted_ablation import ablation_oracle, recommended_oracle  # noqa: E402

K = 3
Q = math.ceil(math.log2(K))
SCALES = (0.25, 1.0, 4.0)
SHOTS = 1024
ROOT = HERE.parents[1]
JSON = ROOT / "results" / "noise_comparison.json"
QAOA_JSON = ROOT / "results" / "qaoa_comparison.json"
TABLE = ROOT / "paper" / "tables" / "noisy.tex"
SMALL = ("Triangle", "Star $S_4$")
RECOMMENDED = "Recommended"
TORINO = dict(T1=185e-6, T2=140.9e-6, cz=4.08e-3, q1=2.711e-4, p1_given_0=0.02002, p0_given_1=0.02295)
CX_ERROR = TORINO["cz"] + 2 * TORINO["q1"]  # cx = one CZ and two single-qubit gates on the target (first order)
DURATIONS_NS = {"sx": 32, "x": 32, "id": 32, "rz": 0, "cx": 68 + 2 * 32, "measure": 1560}


def depolarizing_parameter(error, n_qubits):
    """Parameter of the n-qubit depolarizing channel whose average gate infidelity is `error`: the calibration
    reports average gate errors, and depolarizing_error(p) has infidelity p (d - 1) / d (qiskit-aer's device models
    convert the same way)."""
    d = 2 ** n_qubits
    return error * d / (d - 1)


def device_noise_model():
    nm = NoiseModel(basis_gates=BASIS_GATES)
    nm.add_all_qubit_quantum_error(depolarizing_error(depolarizing_parameter(CX_ERROR, 2), 2), ["cx"])
    nm.add_all_qubit_quantum_error(depolarizing_error(depolarizing_parameter(TORINO["q1"], 1), 1), ["sx", "x"])
    a, b = TORINO["p1_given_0"], TORINO["p0_given_1"]
    nm.add_all_qubit_readout_error(ReadoutError([[1 - a, a], [b, 1 - b]]))
    return nm


def with_idle_relaxation(t):
    """ALAP-schedule a transpiled circuit and add T1/T2 relaxation on every idle period."""
    d = InstructionDurations([(g, None, v) for g, v in DURATIONS_NS.items()], dt=1e-9)
    s = PassManager([SetLayout(Layout.generate_trivial_layout(*t.qregs)), ApplyLayout(),
                     ALAPScheduleAnalysis(d), PadDelay(durations=d)]).run(t)
    n = s.num_qubits
    return RelaxationNoisePass([TORINO["T1"]] * n, [TORINO["T2"]] * n, dt=1e-9, op_types=[Delay])(s)


def decode_binary(index, N):
    return tuple((index >> (u * Q)) & (2 ** Q - 1) for u in range(N))


def decode_one_hot(index, N):
    cols = []
    for u in range(N):
        bits = [(index >> (u * K + k)) & 1 for k in range(K)]
        if sum(bits) != 1:
            return None
        cols.append(bits.index(1))
    return tuple(cols)


def methods(name, N, edges):
    T, opt_w, opt_u = optima(N, K, edges)
    opt_w = set(opt_w)
    proper = {c for c in opt_u if all(c[u] != c[v] for u, v, _ in edges)}
    r_opt = lambda space, good: math.floor(math.pi / 4 * math.sqrt(space / good))
    out = [("Ours (MW)", r_opt(K ** N, len(opt_w)), lambda R: ablation_oracle(N, edges, T, R, "ainit", "msb"), opt_w, "binary"),
           ("$\\mathcal{A}_\\mathrm{init}$ + $\\ge T$", r_opt(K ** N, len(opt_w)),
            lambda R: ablation_oracle(N, edges, T, R, "ainit", "geq"), opt_w, "binary"),
           (RECOMMENDED, r_opt(K ** N, len(opt_w)), lambda R: recommended_oracle(N, edges, T, R)[0], opt_w, "binary")]
    if name in SMALL:
        out.append(("Weighted Belletti-style", r_opt(2 ** (N * Q), len(opt_w)),
                    lambda R: ablation_oracle(N, edges, T, R, "hadamard", "geq"), opt_w, "binary"))
    if proper:
        out.append(("Belletti (unweighted)", r_opt(2 ** (N * Q), len(proper)),
                    lambda R: belletti_oracle(N, K, edges, grover_iterations=R), proper, "binary"))
        out.append(("Unweighted CSP Oracle", r_opt(K ** N, len(proper)),
                    lambda R: belletti_with_our_state_prep(N, [(u, v) for u, v, _ in edges], R), proper, "binary"))
    params = json.loads(QAOA_JSON.read_text())[name]["xy"][-1]["best_params"]
    xy = circuit_xy(Instance(N, edges), params)
    xy.measure_all()
    out.append(("XY-QAOA ($p = 7$)", 7, lambda R: xy, opt_w, "one_hot"))
    return out


def success(probs_or_counts, N, good, enc, sampled):
    dec = decode_binary if enc == "binary" else decode_one_hot
    total = sum(probs_or_counts.values()) if sampled else 1.0
    hit = 0.0
    for key, p in probs_or_counts.items():
        idx = int(key.replace(" ", ""), 2) if sampled else key
        if dec(idx, N) in good:
            hit += p
    return hit / total


def color_qubits(qc, enc, N):
    return list(range(N * Q)) if enc == "binary" else list(range(N * K))


def measure():
    """Rows already in the JSON are kept; each new row is written as soon as it is done."""
    done = {(r["graph"], r["method"]): r for r in json.loads(JSON.read_text())} if JSON.exists() else {}
    rows = []
    for name, N, _, edges in TOPOLOGIES:
        for label, R, build, good, enc in methods(name, N, edges):
            if (name, label) in done:
                rows.append(done[name, label])
                continue
            qc = build(R)
            t = transpile(qc, basis_gates=BASIS_GATES, optimization_level=3, seed_transpiler=SEED)
            body = qc.copy_empty_like()
            for ci in qc.data:
                if ci.operation.name not in ("measure", "barrier"):
                    body.append(ci)
            probs = Statevector(body).probabilities_dict(qargs=color_qubits(qc, enc, N))
            probs = {int(k, 2): v for k, v in probs.items()}
            row = dict(graph=name, method=label, R=R, qubits=qc.num_qubits, depth=t.depth(),
                       P={"0": success(probs, N, good, enc, False)})
            for s in SCALES:
                sim = AerSimulator(noise_model=build_noise_model(s))
                counts = sim.run(t, shots=SHOTS, seed_simulator=SEED).result().get_counts()
                row["P"][str(s)] = success(counts, N, good, enc, True)
            rows.append(row)
            JSON.write_text(json.dumps(rows + [r for k, r in done.items() if r not in rows], indent=1))
            print(f"{name.replace('$', ''):<16}{label.replace('$', ''):<34}R={R:<3}Q={qc.num_qubits:<4}D={t.depth():<7}"
                  + " ".join(f"{k}:{v:.3f}" for k, v in row["P"].items()), flush=True)
    return rows


def good_set(graph, method):
    """The colorings that count as a success for this row: weighted optima, or proper colorings for the unweighted oracles."""
    _, N, _, edges = next(t for t in TOPOLOGIES if t[0] == graph)
    _, opt_w, opt_u = optima(N, K, edges)
    proper = {c for c in opt_u if all(c[u] != c[v] for u, v, _ in edges)}
    return N, proper if "unweighted" in method.lower() or "CSP" in method else set(opt_w)


def measure_device():
    """Add P['device'] and the scheduled duration to every row of the JSON; rows already done are kept."""
    rows = json.loads(JSON.read_text())
    sim = AerSimulator(noise_model=device_noise_model())
    for name, N, _, edges in TOPOLOGIES:
        for label, R, build, good, enc in methods(name, N, edges):
            row = next(r for r in rows if r["graph"] == name and r["method"] == label)
            if "device" in row["P"]:
                continue
            t = transpile(build(R), basis_gates=BASIS_GATES, optimization_level=3, seed_transpiler=SEED)
            assert t.depth() == row["depth"], (name, label)
            s = with_idle_relaxation(t)
            counts = sim.run(s, shots=SHOTS, seed_simulator=SEED).result().get_counts()
            row["P"]["device"] = success(counts, N, good, enc, True)
            row["duration_us"] = s.duration / 1000
            JSON.write_text(json.dumps(rows, indent=1))
            print(f"{name.replace('$', ''):<16}{label.replace('$', ''):<34}{row['duration_us']:>8.1f} us  device:{row['P']['device']:.3f}",
                  flush=True)


def guess(graph, method):
    """Probability that a uniformly random coloring in {0..K-1}^N meets the row's success criterion."""
    N, good = good_set(graph, method)
    return len(good) / K ** N


def floor(graph, method):
    """Success of a fully depolarized run: a uniformly random string on the measured color qubits."""
    N, good = good_set(graph, method)
    return len(good) / 2 ** (N * (K if method.startswith("XY") else Q))


def std_err(p):
    return math.sqrt(p * (1 - p) / SHOTS)


def verdict(r, s):
    """+1 above Random, -1 below, 0 within two standard errors."""
    p, g = r["P"][s], guess(r["graph"], r["method"])
    return 1 if p - g > 2 * std_err(p) else -1 if g - p > 2 * std_err(p) else 0


def facts(rows):
    noisy = [str(s) for s in SCALES]
    by = {(r["graph"], r["method"]): r for r in rows}
    graphs = list(dict.fromkeys(r["graph"] for r in rows))
    ours, geq, wbs, csp = "Ours (MW)", "$\\mathcal{A}_\\mathrm{init}$ + $\\ge T$", "Weighted Belletti-style", "Unweighted CSP Oracle"
    xy = [r for r in rows if r["method"].startswith("XY")]
    grover = [r for r in rows if not r["method"].startswith("XY")]
    out = {f"above_random_{s}": [(r["graph"], r["method"], r["depth"]) for r in rows if verdict(r, s) == 1] for s in noisy}
    deepest = max(r["depth"] for r in rows if verdict(r, "1.0") == 1)
    out["deepest_above_random_1x"] = deepest
    out["nothing_deeper_above_random_1x"] = all(verdict(r, "1.0") < 1 for r in rows if r["depth"] > deepest)
    out["ours_verdict_1x"] = {g: verdict(by[g, ours], "1.0") for g in graphs}
    out["ours_vs_geq_beyond_2se"] = [
        (g, s, by[g, ours]["P"][s], by[g, geq]["P"][s]) for g in graphs for s in noisy
        if abs(by[g, ours]["P"][s] - by[g, geq]["P"][s]) > 2 * math.hypot(std_err(by[g, ours]["P"][s]), std_err(by[g, geq]["P"][s]))]
    out["weighted_belletti_lowest_weighted"] = all(
        by[g, wbs]["P"][s] < min(by[g, m]["P"][s] for m in (ours, geq, RECOMMENDED)) for g in graphs if (g, wbs) in by for s in noisy)
    out["rec_shallower_than_ours"] = all(by[g, RECOMMENDED]["depth"] < by[g, ours]["depth"] for g in graphs)
    out["rec_depths"] = (min(by[g, RECOMMENDED]["depth"] for g in graphs), max(by[g, RECOMMENDED]["depth"] for g in graphs))
    out["ours_depths"] = (min(by[g, ours]["depth"] for g in graphs), max(by[g, ours]["depth"] for g in graphs))
    out["rec_verdicts"] = {s: [verdict(by[g, RECOMMENDED], s) for g in graphs] for s in noisy + ["device"]}
    weighted = lambda g: [m for m in (ours, geq, RECOMMENDED, wbs) if (g, m) in by]
    out["rec_best_weighted"] = {s: [g for g in graphs if by[g, RECOMMENDED]["P"][s] == max(by[g, m]["P"][s] for m in weighted(g))]
                                for s in ("0.25", "1.0")}
    out["rec_within_2se_of_best_weighted"] = all(
        max(by[g, m]["P"][s] for m in weighted(g)) - by[g, RECOMMENDED]["P"][s]
        <= 2 * math.hypot(std_err(by[g, RECOMMENDED]["P"][s]), std_err(max(by[g, m]["P"][s] for m in weighted(g))))
        for g in graphs for s in ("0.25", "1.0"))
    rec_big = [by[g, RECOMMENDED]["depth"] for g in graphs if g not in SMALL]
    out["rec_depths_larger_graphs"] = (min(rec_big), max(rec_big))
    out["csp_highest_0.25_1x"] = all(
        by[g, csp]["P"][s] == max(by[g, m]["P"][s] for (h, m) in by if h == g) for g in graphs if (g, csp) in by
        for s in ("0.25", "1.0"))
    out["criteria_coincide"] = [g for g in graphs if (g, csp) in by and good_set(g, csp) == good_set(g, ours)]
    out["xy_4x"] = (min(r["P"]["4.0"] for r in xy), max(r["P"]["4.0"] for r in xy))
    out["grover_4x"] = (min(r["P"]["4.0"] for r in grover), max(r["P"]["4.0"] for r in grover))
    out["xy_lowest_4x_every_graph"] = all(
        r["P"]["4.0"] < min(by[g, m]["P"]["4.0"] for (g, m) in by if g == r["graph"] and m != r["method"]) for r in xy)
    out["xy_depths"] = (min(r["depth"] for r in xy), max(r["depth"] for r in xy))
    out["csp_depths"] = (min(by[g, csp]["depth"] for g in graphs if (g, csp) in by), max(by[g, csp]["depth"] for g in graphs if (g, csp) in by))
    out["floor_ratio_binary_over_one_hot"] = sorted({round(floor(g, ours) / floor(g, "XY"), 6) for g in graphs})
    big = [by[g, m]["depth"] for g in graphs if g not in SMALL for m in (ours, geq)]
    out["weighted_depths_larger_graphs"] = (min(big), max(big))
    out["max_std_err"] = max(std_err(r["P"][s]) for r in rows for s in noisy + ["device"])
    out["above_random_device"] = [(r["graph"], r["method"], r["depth"]) for r in rows if verdict(r, "device") == 1]
    out["ours_verdict_device"] = {g: verdict(by[g, ours], "device") for g in graphs}
    out["device_below_1x_up_to_depth"] = max(d for d in (r["depth"] for r in rows)
                                             if all(q["P"]["device"] < q["P"]["1.0"] for q in rows if q["depth"] <= d))
    out["durations_us"] = (min(r["duration_us"] for r in rows), max(r["duration_us"] for r in rows))
    out["ours_durations_us"] = {g: round(by[g, ours]["duration_us"], 1) for g in graphs}
    out["longer_than_T1"] = [(r["graph"], r["method"]) for r in rows if r["duration_us"] > TORINO["T1"] * 1e6]
    out["csp_highest_device"] = all(by[g, csp]["P"]["device"] == max(by[g, m]["P"]["device"] for (h, m) in by if h == g)
                                    for g in graphs if (g, csp) in by)
    return out


def table(rows):
    lines = [r"""\begin{table*}[!t]
\caption{Success probability of every method under two noise models: gate depolarizing (parameter $5 \times 10^{-3}$ on CX and $2 \times 10^{-4}$ on single-qubit gates, scaled by the factor in the header; no idle or readout errors), and a device model. Each method runs at its own optimum: Grover oracles at the optimal $R$ for their search space, XY-QAOA with the best $p = 7$ angles of Table~\ref{tab:empirical_scaling}. Success means a weighted optimum, except for the two unweighted oracles (a proper coloring); on the four 3-colorable graphs every proper coloring is a weighted optimum, so both criteria select the same set, and $K_4$ has no proper 3-coloring. Noise-free values are exact; noisy values are sampled with $1024$ shots (standard error at most $0.016$). Device model: median calibration of the IBM Heron processor \texttt{ibm\_torino}~\cite{torino2025} (gate and readout errors, $T_1$/$T_2$ relaxation while idle; Section~\ref{sec:noise_sweep}). Random is the probability that a uniformly random coloring meets the same criterion. Depth counts the final measurement layer, as in Table~\ref{tab:results_n}. Recommended is $\mathcal{A}_\mathrm{init}$ with the ripple-carry comparator and the cheaper adder for the graph (Section~\ref{sec:ablation}). Weighted Belletti-style is Hadamard initialization with validity flags and a $\ge T$ comparator (Table~\ref{tab:ablation}); on the three larger graphs one noisy point would take hours to simulate. Script: \texttt{noise\_comparison.py}.}
\label{tab:noisy}
\centering
\setlength{\tabcolsep}{4pt}
\begin{tabular}{ll rrr rrrr r r}
\toprule
& & & & & \multicolumn{4}{c}{Gate depolarizing, scale} & Device & \\
\cmidrule(lr){6-9}
Graph & Method & $R$ or $p$ & Qubits & Depth & $0$ & $0.25\times$ & $1\times$ & $4\times$ & model & Random \\"""]
    last = None
    for r in rows:
        if r["graph"] != last:
            lines.append("\\midrule")
        g = r["graph"] if r["graph"] != last else ""
        last = r["graph"]
        lines.append(f"{g} & {r['method']} & {r['R']} & {r['qubits']} & {r['depth']:,} & ".replace(",", "{,}")
                     + " & ".join(f"{r['P'][k]:.3f}" for k in ("0", "0.25", "1.0", "4.0", "device")) + f" & {guess(r['graph'], r['method']):.3f} \\\\")
    lines.append("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    return "\n".join(lines)


def main():
    if "--table" in sys.argv:
        rows = json.loads(JSON.read_text())
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(table(rows))
        print(f"wrote {TABLE.relative_to(ROOT)}")
        for k, v in facts(rows).items():
            print(k, v)
        return
    if "--device" in sys.argv:
        measure_device()
        return
    rows = measure()
    JSON.write_text(json.dumps(rows, indent=1))
    print(f"wrote {JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
