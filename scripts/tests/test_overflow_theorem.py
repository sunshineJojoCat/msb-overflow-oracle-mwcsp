"""Theorem 1 (MSB overflow) holds exhaustively for small W_max, and the controlled adder is the modular addition it assumes.

Run: .venv/bin/python scripts/tests/test_overflow_theorem.py
"""
import math
import pathlib
import sys

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reproducibility"))
from verify_table2 import add_constant, dec_constant  # noqa: E402


def width(w_max):
    return math.ceil(math.log2(w_max + 1)) + 1


def test_theorem_statements_exhaustively():
    for w_max in range(1, 130):
        S = width(w_max)
        for target in range(0, w_max + 1):
            offset = 2 ** (S - 1) - target
            assert 1 <= offset <= 2 ** (S - 1), "(a) offset out of range"
            if target >= 1:
                assert not offset >> (S - 1) & 1, "(a) offset alone sets the MSB"
            for sigma in range(0, w_max + 1):
                assert offset + sigma < 2 ** S, "(b) wrap-around"
                assert ((offset + sigma) >> (S - 1) & 1) == (sigma >= target), "(c) flag != (sigma >= Target)"


def test_offset_is_unique_for_positive_target():
    """Corollary: among all register values O in [0, 2^S), only 2^{S-1} - T makes the MSB of (O + sigma) mod 2^S equal
    to (sigma >= T) for every score; for T = 0 the 2^{S-1} - W_max values O in [2^{S-1}, 2^S - 1 - W_max] all do."""
    for w_max in range(1, 70):
        S = width(w_max)
        for target in range(0, w_max + 1):
            good = [o for o in range(2 ** S)
                    if all((((o + s) % 2 ** S) >> (S - 1) & 1) == (s >= target) for s in range(w_max + 1))]
            if target >= 1:
                assert good == [2 ** (S - 1) - target], (w_max, target, good)
            else:
                assert good == list(range(2 ** (S - 1), 2 ** S - w_max)), (w_max, good)
                assert (len(good) == 1) == (w_max == 2 ** (S - 1) - 1), "T = 0: unique exactly when W_max = 2^{S-1} - 1"


def basis_value(qc, n):
    probs = Statevector(qc).probabilities_dict()
    (key, p), = [(k, v) for k, v in probs.items() if v > 1e-9]
    assert abs(p - 1) < 1e-9
    return int(key, 2)


def test_adder_is_modular_addition_and_uncomputes():
    for S in (3, 4):
        for start in range(2 ** S):
            for w in range(1, 2 ** (S - 1)):
                for ctrl in (0, 1):
                    qc = QuantumCircuit(S + 1)
                    if ctrl:
                        qc.x(0)
                    for b in range(S):
                        if start >> b & 1:
                            qc.x(1 + b)
                    add_constant(qc, w, 0, list(range(1, S + 1)))
                    got = basis_value(qc, S + 1) >> 1
                    assert got == ((start + w) % 2 ** S if ctrl else start), (S, start, w, ctrl, got)
                    dec_constant(qc, w, 0, list(range(1, S + 1)))
                    assert basis_value(qc, S + 1) >> 1 == start, "uncompute did not restore the register"


def test_mwvc_folded_score():
    """Future-work MWVC oracle (Eq. mwvc_score): sigma' = 2^{S_V} (covered edges) + complement weight passes
    T' = 2^{S_V}|E| + W_V - T_min exactly for covers of cost <= T_min, and the register never wraps."""
    import itertools
    import random
    rng = random.Random(2026)
    for _ in range(300):
        n = rng.randint(2, 7)
        edges = [e for e in itertools.combinations(range(n), 2) if rng.random() < 0.5] or [(0, 1)]
        w = [rng.randint(1, 9) for _ in range(n)]
        W_V, S_V = sum(w), math.ceil(math.log2(sum(w) + 1))
        W_prime = 2 ** S_V * len(edges) + W_V
        S = width(W_prime)
        assert S <= S_V + math.ceil(math.log2(len(edges) + 1)) + 1
        for t_min in range(0, W_V + 1):
            T_prime = 2 ** S_V * len(edges) + W_V - t_min
            for x in itertools.product((0, 1), repeat=n):
                covered = sum(1 for u, v in edges if x[u] or x[v])
                sigma = 2 ** S_V * covered + sum(wi for wi, xi in zip(w, x) if not xi)
                is_cover, cost = covered == len(edges), sum(wi for wi, xi in zip(w, x) if xi)
                r = 2 ** (S - 1) - T_prime + sigma
                assert 0 <= r < 2 ** S, "register wraps"
                assert (r >> (S - 1) & 1) == (is_cover and cost <= t_min), (edges, w, t_min, x)


if __name__ == "__main__":
    test_theorem_statements_exhaustively()
    test_offset_is_unique_for_positive_target()
    test_adder_is_modular_addition_and_uncomputes()
    test_mwvc_folded_score()
    print("test_overflow_theorem: all passed")
