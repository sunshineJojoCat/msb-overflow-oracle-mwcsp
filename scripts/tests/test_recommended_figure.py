"""Fig. before_after, panel (c) (drawn by scripts/figures/generate_all_figures.py) shows the comparator stage of the
recommended design as weighted_ablation.ablation_oracle(..., "ainit", "carry", adder) builds it: X gates load
2^(S-1) - T into the const register, Cuccaro's MAJ chain runs over (carry, score, const), one CNOT goes from the
carry-out to the phase qubit, the chain is undone, and the X gates are undone. The score register has S - 1 bits,
one fewer than the MSB design of panel (b).

Run: .venv/bin/python scripts/tests/test_recommended_figure.py
"""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "baselines"))
from weighted_ablation import ablation_oracle  # noqa: E402

EDGES = [(0, 1, 1), (1, 2, 2), (0, 2, 3)]
N, T = 3, 4


def stage(qc):
    """The gates around the only CNOT onto the phase qubit, as (name, register names and indices)."""
    named = [(ci.operation.name, tuple((qc.find_bit(b).registers[0][0].name, qc.find_bit(b).registers[0][1])
                                       for b in ci.qubits)) for ci in qc.data]
    hits = [i for i, (name, qs) in enumerate(named) if name == "cx" and qs[-1][0] == "phase"]
    assert len(hits) == 1, hits
    return named, hits[0]


def expected_chain(s):
    cin = [("carry", 0)] + [("weight", i) for i in range(s - 1)]
    return [g for i in range(s) for g in (("cx", (("weight", i), ("score", i))), ("cx", (("weight", i), cin[i])),
                                          ("ccx", (cin[i], ("score", i), ("weight", i))))]


def undo(chain):
    return [g for i in reversed(range(0, len(chain), 3)) for g in reversed(chain[i:i + 3])]


def test_panel_c_matches_the_oracle():
    s = math.ceil(math.log2(sum(w for *_, w in EDGES) + 1))
    loads = [("x", (("weight", i),)) for i in range(s) if ((2 ** s - T) >> i) & 1]
    chain = expected_chain(s)
    for adder in ("inc", "rc"):
        qc = ablation_oracle(N, EDGES, T, 1, "ainit", "carry", adder)
        assert qc.qregs[[r.name for r in qc.qregs].index("score")].size == s
        named, at = stage(qc)
        before, after = named[at - len(loads) - len(chain):at], named[at + 1:at + 1 + len(chain) + len(loads)]
        assert before == loads + chain, (adder, before)
        assert named[at] == ("cx", (("weight", s - 1), ("phase", 0))), named[at]
        assert after == undo(chain) + loads, (adder, after)
    msb = ablation_oracle(N, EDGES, T, 1, "ainit", "msb", "inc")
    assert msb.qregs[[r.name for r in msb.qregs].index("score")].size == s + 1


if __name__ == "__main__":
    test_panel_c_matches_the_oracle()
    print("test_recommended_figure: panel (c) matches the ripple-carry comparator of ablation_oracle")
