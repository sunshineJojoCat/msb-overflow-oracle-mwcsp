"""Fault-tolerant resource counts (T-count, T-depth, arbitrary rotations) for any circuit in this package.

Pipeline: HighLevelSynthesis with the T-count metric decomposes every MCX into Toffoli and relative-phase Toffoli
gates (exact Clifford+T); then transpile at optimization level 1 to {cx, h, s, sdg, t, tdg, x, rz}. Level 1 is used
because levels 2-3 resynthesize two-qubit blocks into rotations with arbitrary angles. Each remaining rz is
classified by its angle: an odd multiple of pi/4 is a T gate, a multiple of pi/2 is Clifford, anything else is an
arbitrary rotation (for K = 3 only the state-preparation R_y angles), which a fault-tolerant compiler would
synthesize separately. The default MCX synthesis (two-qubit-count metric) instead leaves pi/8 phases, which are
not Clifford+T. tests/test_ft_resources.py checks that the pipeline preserves the unitary.
"""
import math

from qiskit import transpile
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import HighLevelSynthesis
from qiskit.transpiler.passes.synthesis.high_level_synthesis import OptimizationMetric

from verify_table2 import SEED

CLIFFORD_T = ["cx", "h", "s", "sdg", "t", "tdg", "x", "rz"]


def to_clifford_t(qc, qubits_initially_zero=True):
    """`qubits_initially_zero` must be False for a circuit fragment taken from inside a larger circuit."""
    hls = HighLevelSynthesis(basis_gates=CLIFFORD_T + ["u", "ry", "ch", "ccx", "rccx"],
                             qubits_initially_zero=qubits_initially_zero, optimization_metric=OptimizationMetric.COUNT_T)
    return transpile(PassManager([hls]).run(qc), basis_gates=CLIFFORD_T, optimization_level=1, seed_transpiler=SEED)


def gate_kind(ci):
    """'T', 'R' (arbitrary rotation) or 'C' (Clifford) for one instruction of a to_clifford_t circuit."""
    name = ci.operation.name
    if name in ("t", "tdg"):
        return "T"
    if name == "rz":
        k = float(ci.operation.params[0]) / (math.pi / 4)
        if abs(k - round(k)) < 1e-9:
            return "T" if round(k) % 2 else "C"
        return "R"
    return "C"


def counts(t):
    kinds = [gate_kind(ci) for ci in t.data]
    return dict(T=kinds.count("T"), T_depth=t.depth(filter_function=lambda ci: gate_kind(ci) == "T"),
                rotations=kinds.count("R"))


def ft_counts(qc, qubits_initially_zero=True):
    return counts(to_clifford_t(qc, qubits_initially_zero))
