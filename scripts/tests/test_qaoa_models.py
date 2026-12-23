"""The numpy QAOA simulators used for optimization give the same states as the Qiskit circuits used for gate counts.

Run: .venv/bin/python scripts/tests/test_qaoa_models.py
"""
import math
import pathlib
import sys

import numpy as np
from qiskit.quantum_info import Statevector

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "baselines"))
from benchmarks import TOPOLOGIES  # noqa: E402
from qaoa_models import Instance, OneHotSubspace, circuit_x, circuit_xy, state_x, state_xy  # noqa: E402

TOL = 1e-12


def fidelity(a, b):
    return abs(np.vdot(a, b)) ** 2


def angles(rng, p):
    return rng.uniform(-math.pi, math.pi, 2 * p)


def test_numpy_simulators_equal_qiskit_circuits():
    rng = np.random.default_rng(2026)
    for name, N, _, E in TOPOLOGIES:
        inst = Instance(N, E)
        for p in (1, 2, 3):
            x = angles(rng, p)
            for lam in (5.0, 30.0):
                f = fidelity(Statevector(circuit_x(inst, lam, x)).data, state_x(inst, inst.ising(lam), x))
                assert f > 1 - TOL, f"{name} X mixer lambda={lam} p={p}: fidelity {f}"
            f = fidelity(Statevector(circuit_xy(inst, x)).data, state_xy(inst, x))
            assert f > 1 - TOL, f"{name} XY mixer p={p}: fidelity {f}"


def test_xy_subspace_simulator_equals_full_simulator_and_stays_valid():
    rng = np.random.default_rng(7)
    for name, N, _, E in TOPOLOGIES:
        inst = Instance(N, E)
        sub = OneHotSubspace(inst)
        for p in (1, 4):
            x = angles(rng, p)
            full = state_xy(inst, x)
            f = fidelity(sub.to_full(sub.state(x)), full)
            assert f > 1 - TOL, f"{name} p={p}: subspace fidelity {f}"
            valid = float(np.sum(np.abs(full[inst.valid]) ** 2))
            assert valid > 1 - TOL, f"{name} p={p}: XY state leaks out of one-hot ({valid})"


def test_check_catches_a_wrong_mixer_angle():
    _, N, _, E = TOPOLOGIES[0]
    inst = Instance(N, E)
    x = np.array([0.7, 1.1])
    wrong = x * np.array([1.0, 1.1])
    assert fidelity(Statevector(circuit_xy(inst, x)).data, state_xy(inst, wrong)) < 1 - 1e-3


if __name__ == "__main__":
    test_numpy_simulators_equal_qiskit_circuits()
    test_xy_subspace_simulator_equals_full_simulator_and_stays_valid()
    test_check_catches_a_wrong_mixer_angle()
    print(f"test_qaoa_models: all passed on {len(TOPOLOGIES)} benchmarks (tolerance {TOL})")
