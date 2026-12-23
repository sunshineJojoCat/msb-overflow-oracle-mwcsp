"""The device noise model reproduces the calibration's average gate errors (not the depolarizing parameter).

Run: .venv/bin/python scripts/tests/test_device_noise.py
"""
import math
import pathlib
import sys

from qiskit.quantum_info import average_gate_fidelity

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reproducibility"))
from noise_comparison import CX_ERROR, TORINO, device_noise_model  # noqa: E402


def infidelity(nm, gate, n_qubits):
    error = nm._default_quantum_errors[gate]
    assert error.num_qubits == n_qubits
    return 1 - average_gate_fidelity(error)


def test_gate_errors_equal_calibration():
    nm = device_noise_model()
    assert math.isclose(infidelity(nm, "cx", 2), CX_ERROR, rel_tol=1e-9), infidelity(nm, "cx", 2)
    assert math.isclose(CX_ERROR, TORINO["cz"] + 2 * TORINO["q1"])
    for g in ("sx", "x"):
        assert math.isclose(infidelity(nm, g, 1), TORINO["q1"], rel_tol=1e-9), (g, infidelity(nm, g, 1))


if __name__ == "__main__":
    test_gate_errors_equal_calibration()
    print("ok")
