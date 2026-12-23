"""Shukla-Vedula state preparation (A_init) is exact for every K, and obeys the Lemma 2 gate bound.

Run: .venv/bin/python scripts/tests/test_state_prep.py
"""
import math
import pathlib
import sys

import numpy as np
from qiskit.quantum_info import Statevector

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reproducibility"))
from verify_table2 import _create_superposition_subcircuit  # noqa: E402

K_RANGE = range(2, 65)


def test_uniform_over_valid_colors_and_zero_on_phantoms():
    for K in K_RANGE:
        q = math.ceil(math.log2(K))
        amps = Statevector(_create_superposition_subcircuit(K, q)).data
        valid, phantom = amps[:K], amps[K:]
        assert np.allclose(valid, 1 / math.sqrt(K), atol=1e-12), f"K={K}: valid amplitudes are not all +1/sqrt(K): {np.round(valid, 6)}"
        assert np.allclose(phantom, 0, atol=1e-12), f"K={K}: phantom amplitude {np.round(np.abs(phantom), 6)}"


def test_controlled_gate_count_within_lemma_bound():
    for K in K_RANGE:
        q = math.ceil(math.log2(K))
        ops = _create_superposition_subcircuit(K, q).count_ops()
        controlled = ops.get("ch", 0) + ops.get("cry", 0)
        assert controlled <= 2 * (q - 1), f"K={K}: {controlled} controlled gates > 2(q-1) = {2 * (q - 1)}"


if __name__ == "__main__":
    test_uniform_over_valid_colors_and_zero_on_phantoms()
    test_controlled_gate_count_within_lemma_bound()
    print(f"test_state_prep: all passed for K = {K_RANGE.start}..{K_RANGE.stop - 1}")
