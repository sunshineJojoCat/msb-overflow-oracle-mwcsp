"""Frustrated instances, where the edge weights decide the optimum (Section IV-B, new table).

For each instance: classical facts (T, |S*| with and without weights), resources of one Min Width iteration,
and the exact success probability after R Grover iterations from a noise-free statevector. The simulated
P(R) is compared with Grover's closed form sin^2((2R+1) theta), theta = asin(sqrt(|S*|/K^N)); agreement at
every R shows that the oracle marks exactly the weighted optima.

Run: .venv/bin/python scripts/reproducibility/frustrated_benchmarks.py
"""
import math
import pathlib
import sys
from itertools import product

from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from verify_table2 import BASIS_GATES, SEED, create_min_width_oracle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from benchmarks import FRUSTRATED, TOPOLOGIES  # noqa: E402

SIM = AerSimulator(method="statevector")


def instances():
    k4 = next(t for t in TOPOLOGIES if "K_4" in t[0])
    return [k4, *FRUSTRATED]


def optima(N, K, edges):
    cols = list(product(range(K), repeat=N))
    weight = {c: sum(x for u, v, x in edges if c[u] != c[v]) for c in cols}
    count = {c: sum(1 for u, v, _ in edges if c[u] != c[v]) for c in cols}
    best_w, best_n = max(weight.values()), max(count.values())
    opt_w = [c for c in cols if weight[c] == best_w]
    opt_u = {c for c in cols if count[c] == best_n}
    return best_w, opt_w, opt_u


def p_optimal(N, K, edges, T, R, opt_set):
    q = math.ceil(math.log2(K))
    qc = create_min_width_oracle(N, K, edges, T, R)
    qc.remove_final_measurements()
    qc.save_statevector()
    sv = SIM.run(transpile(qc, SIM, optimization_level=1, seed_transpiler=SEED)).result().get_statevector()
    probs = Statevector(sv).probabilities(qargs=list(range(N * q)))
    mask = (1 << q) - 1
    return sum(p for idx, p in enumerate(probs) if tuple((idx >> (u * q)) & mask for u in range(N)) in opt_set)


def design_qubits(N, K, edges, T):
    """Qubits of one run of every oracle design the paper simulates, keyed by design. Section IV uses it: a
    benchmark must fit the simulation limit with the widest design, the frustrated instances only with Min Width."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "baselines"))
    import weighted_ablation as wa  # imports this module, so it cannot be imported at the top
    from belletti_baseline import belletti_oracle
    from verify_table2 import belletti_auto_chunk_size, create_balanced_oracle, create_min_depth_oracle
    q = {"Min Width": create_min_width_oracle(N, K, edges, T).num_qubits,
         "Min Depth": create_min_depth_oracle(N, K, edges, T).num_qubits,
         "Balanced": create_balanced_oracle(N, K, edges, belletti_auto_chunk_size(len(edges)), T).num_qubits,
         "Belletti": belletti_oracle(N, K, edges).num_qubits,
         "Recommended": wa.recommended_oracle(N, edges, T, 1)[0].num_qubits}
    q |= {"/".join(v): wa.ablation_oracle(N, edges, T, 1, *v).num_qubits for v in wa.VARIANTS}
    q |= {f"ainit/{c}/rc": wa.ablation_oracle(N, edges, T, 1, "ainit", c, "rc").num_qubits for c in ("msb", "geq", "carry", "exact")}
    return q


def main():
    print(f"{'Instance':<26}{'N':>3}{'|E|':>5}{'W_max':>7}{'T':>5}{'S':>4}{'Off':>5}{'|S*w|':>7}{'|S*unw|':>9}{'|S*w&u|':>9}"
          f"{'Q_MW':>6}{'D_MW':>8}{'R':>4}{'P_opt(R)':>10}{'theory':>9}{'max|dev|':>10}{'guess':>8}")
    for name, N, K, edges in instances():
        T, opt_w, opt_u = optima(N, K, edges)
        n_unw, n_both = len(opt_u), len(set(opt_w) & opt_u)
        W = sum(x for *_, x in edges)
        S = math.ceil(math.log2(W + 1)) + 1
        M, n_w = K ** N, len(opt_w)
        theta = math.asin(math.sqrt(n_w / M))
        R = math.floor((math.pi / 4) * math.sqrt(M / n_w))
        one = create_min_width_oracle(N, K, edges, T, 1)
        depth = transpile(one, basis_gates=BASIS_GATES, optimization_level=3, seed_transpiler=SEED).depth()
        opt_set = set(opt_w)
        dev = max(abs(p_optimal(N, K, edges, T, r, opt_set) - math.sin((2 * r + 1) * theta) ** 2) for r in range(1, R + 1))
        p = p_optimal(N, K, edges, T, R, opt_set)
        print(f"{name.replace('$', ''):<26}{N:>3}{len(edges):>5}{W:>7}{T:>5}{S:>4}{2 ** (S - 1) - T:>5}{n_w:>7}{n_unw:>9}{n_both:>9}"
              f"{one.num_qubits:>6}{depth:>8}{R:>4}{p:>10.4f}{math.sin((2 * R + 1) * theta) ** 2:>9.4f}{dev:>10.1e}{n_w / M:>8.4f}",
              flush=True)


if __name__ == "__main__":
    main()
