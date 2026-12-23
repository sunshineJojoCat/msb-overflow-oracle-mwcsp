"""Numbers quoted in the paper text that follow from definitions, not from simulation.

Run: .venv/bin/python scripts/reproducibility/derived_numbers.py
"""
import math
from itertools import product

from verify_table2 import TOPOLOGIES, classical_best_score


def accumulator_width(w_max: int) -> int:
    return math.ceil(math.log2(w_max + 1)) + 1


def optimal_count(N, K, edges, target):
    return sum(1 for c in product(range(K), repeat=N)
               if sum(w for u, v, w in edges if c[u] != c[v]) == target)


def grover_R(M, n_opt=1):
    return math.floor((math.pi / 4) * math.sqrt(M / n_opt))


def main():
    K, q = 3, 2
    print("== Benchmark instances: S, Target, Offset (Algorithm 2, line 2) ==")
    print(f"{'Graph':<18}{'N':>3}{'|E|':>5}{'W_max':>7}{'S':>4}{'T':>5}{'Offset':>8}{'binary':>10}{'|S*|':>6}{'R':>4}")
    for name, N, _, edges in TOPOLOGIES:
        w_max = sum(w for *_, w in edges)
        S = accumulator_width(w_max)
        T = classical_best_score(N, K, edges)
        offset = 2 ** (S - 1) - T
        n_opt = optimal_count(N, K, edges, T)
        print(f"{name.replace('$', ''):<18}{N:>3}{len(edges):>5}{w_max:>7}{S:>4}{T:>5}{offset:>8}{offset:>{10}b}"
              f"{n_opt:>6}{grover_R(K ** N, n_opt):>4}")

    print("\n== Random baselines (tab:noisy, tab:correctness): P(optimal) of a random guess ==")
    print(f"{'Graph':<18}{'random bitstring |S*|/2^(Nq)':>30}{'random valid coloring |S*|/K^N':>34}")
    for name, N, _, edges in TOPOLOGIES:
        n_opt = optimal_count(N, K, edges, classical_best_score(N, K, edges))
        print(f"{name.replace('$', ''):<18}{n_opt / 2 ** (N * q):>30.3f}{n_opt / K ** N:>34.3f}")

    print("\n== Phantom amplitude under Hadamard initialization (K=3, q=2) ==")
    for N in (5, 12, 16):
        print(f"N={N:>2}: phantom fraction 1-(3/4)^N = {1 - (K / 2 ** q) ** N:.4f}")

    print("\n== Grover iterations R = floor(pi/4 sqrt(3^N)) for one marked state ==")
    for N in (12, 20, 100):
        print(f"N={N:>3}: R = {grover_R(K ** N):.4g}")


if __name__ == "__main__":
    main()
