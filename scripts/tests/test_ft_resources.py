"""The Clifford+T pipeline used for T-count and T-depth preserves the circuit and classifies gates correctly.

Run: .venv/bin/python scripts/tests/test_ft_resources.py
"""
import math
import pathlib
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector, random_statevector

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reproducibility"))
from ft_resources import counts, gate_kind, to_clifford_t  # noqa: E402
from verify_table2 import TOPOLOGIES, build_incrementor, classical_best_score, create_min_width_oracle  # noqa: E402


def test_mcx_and_incrementer_are_exact_clifford_t():
    for c in (2, 3, 5, 7):
        qc = QuantumCircuit(c + 4)
        qc.mcx(list(range(c)), c)
        t = to_clifford_t(qc, qubits_initially_zero=False)
        assert Operator(t).equiv(Operator(qc)), f"MCX with {c} controls changed"
        assert counts(t)["rotations"] == 0, f"MCX with {c} controls left non-Clifford+T rotations"
    qc = QuantumCircuit(9)
    qc.compose(build_incrementor(5), qubits=list(range(6)), inplace=True)
    t = to_clifford_t(qc, qubits_initially_zero=False)
    assert Operator(t).equiv(Operator(qc)) and counts(t)["rotations"] == 0


def test_min_width_oracle_state_is_preserved_and_only_state_prep_rotations_remain():
    _, N, K, E = TOPOLOGIES[0]
    qc = create_min_width_oracle(N, K, E, classical_best_score(N, K, E), 1)
    qc.remove_final_measurements()
    ref = Statevector(qc).data
    full = to_clifford_t(qc)
    assert abs(np.vdot(ref, Statevector(full).data)) > 1 - 1e-9, "output from |0...0> changed"
    assert counts(full)["rotations"] == 3 * N, counts(full)
    fragment = to_clifford_t(qc, qubits_initially_zero=False)
    rng = np.random.default_rng(2026)
    for _ in range(3):
        psi = random_statevector(2 ** qc.num_qubits, seed=int(rng.integers(1 << 31)))
        f = abs(np.vdot(psi.evolve(qc).data, psi.evolve(fragment).data))
        assert f > 1 - 1e-9, f"fragment pipeline changed the unitary (overlap {f})"


def test_gate_kind():
    qc = QuantumCircuit(1)
    qc.rz(math.pi / 4, 0); qc.rz(math.pi / 2, 0); qc.rz(0.3, 0); qc.t(0); qc.rz(-3 * math.pi / 4, 0)
    assert [gate_kind(ci) for ci in qc.data] == ["T", "C", "R", "T", "T"]


if __name__ == "__main__":
    test_gate_kind()
    test_mcx_and_incrementer_are_exact_clifford_t()
    test_min_width_oracle_state_is_preserved_and_only_state_prep_rotations_remain()
    print("test_ft_resources: all passed")
