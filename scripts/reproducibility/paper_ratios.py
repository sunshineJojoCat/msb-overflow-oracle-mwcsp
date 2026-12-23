"""Resource counts and the ratios between them that the paper text quotes (Tables II and V, Sections IV-D/H).

Run: .venv/bin/python scripts/reproducibility/paper_ratios.py
"""
import math
import pathlib
import sys

from qiskit import transpile
from qiskit_aer import AerSimulator

from verify_table2 import (BASIS_GATES, SEED, TOPOLOGIES, belletti_auto_chunk_size, classical_best_score,
                           create_balanced_oracle, create_min_depth_oracle, create_min_width_oracle)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "baselines"))
from belletti_baseline import belletti_oracle  # noqa: E402
from belletti_vs_state_prep import belletti_with_our_state_prep  # noqa: E402

K = 3
SIM = AerSimulator()


def resources(qc):
    return qc.num_qubits, transpile(qc, SIM, basis_gates=BASIS_GATES, optimization_level=3, seed_transpiler=SEED).depth()


def pct(new, ref):
    return 100 * (new - ref) / ref


def main():
    print(f"{'Graph':<16}{'MW Q/D':>12}{'MD Q/D':>12}{'Bal Q/D':>12}{'MD vs MW':>10}{'Bal vs MW':>10}"
          f"{'Bell Q/D':>12}{'CSP Q/D':>12}{'CSP dD':>8}{'MW/Bell D':>10}{'QAOA Q':>8}{'kappa':>7}")
    for name, N, _, edges in TOPOLOGIES:
        T = classical_best_score(N, K, edges)
        S = math.ceil(math.log2(sum(w for *_, w in edges) + 1)) + 1
        mw = resources(create_min_width_oracle(N, K, edges, T, 1))
        md = resources(create_min_depth_oracle(N, K, edges, T, 1))
        bal = resources(create_balanced_oracle(N, K, edges, belletti_auto_chunk_size(len(edges)), T, 1))
        bell = resources(belletti_oracle(N, K, edges, grover_iterations=1))
        csp = resources(belletti_with_our_state_prep(N, [(u, v) for u, v, _ in edges], 1))
        kappa = mw[1] / (len(edges) * S ** 2)
        print(f"{name.replace('$', ''):<16}{'%d/%d' % mw:>12}{'%d/%d' % md:>12}{'%d/%d' % bal:>12}"
              f"{pct(md[1], mw[1]):>9.1f}%{pct(bal[1], mw[1]):>9.1f}%{'%d/%d' % bell:>12}{'%d/%d' % csp:>12}"
              f"{pct(csp[1], bell[1]):>7.0f}%{mw[1] / bell[1]:>9.2f}x{K * N:>8}{kappa:>7.2f}")
    print("\nMD/Bal vs MW and CSP dD are depth changes (negative = shallower). QAOA Q = one-hot qubits K*N.")


if __name__ == "__main__":
    main()
