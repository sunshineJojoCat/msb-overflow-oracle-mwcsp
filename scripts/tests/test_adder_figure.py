"""Fig. 3 (fig_circuit_adder.pdf, drawn by scripts/figures/generate_all_figures.py) shows exactly the gates that the
oracle's adder applies: Add(w=3) on a 4-bit score register controlled by |ans>.

Run: .venv/bin/python scripts/tests/test_adder_figure.py
"""
import pathlib
import sys

from qiskit import QuantumCircuit

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reproducibility"))
from verify_table2 import add_constant  # noqa: E402

ANS, S0, S1, S2, S3 = range(5)
FIGURE = [  # (controls, target), left to right, as drawn in Fig. 3
    ((ANS, S0, S1, S2), S3), ((ANS, S0, S1), S2), ((ANS, S0), S1), ((ANS,), S0),
    ((ANS, S1, S2), S3), ((ANS, S1), S2), ((ANS,), S1),
]


def test_figure_matches_add_constant():
    qc = QuantumCircuit(5)
    add_constant(qc, 3, ANS, [S0, S1, S2, S3])
    gates = [(tuple(qc.find_bit(b).index for b in ci.qubits[:-1]), qc.find_bit(ci.qubits[-1]).index) for ci in qc.data]
    assert all(ci.operation.name in ("cx", "ccx", "mcx") for ci in qc.data), [ci.operation.name for ci in qc.data]
    assert gates == FIGURE, gates


if __name__ == "__main__":
    test_figure_matches_add_constant()
    print("test_adder_figure: Fig. 3 matches add_constant(w=3)")
