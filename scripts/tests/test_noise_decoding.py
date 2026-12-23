"""Noise-table scoring must not count invalid ("phantom") colors or invalid one-hot strings as optimal hits.

Run: .venv/bin/python scripts/tests/test_noise_decoding.py
"""
import itertools
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reproducibility"))
from noise_comparison import good_set, success  # noqa: E402
from noisy_simulation import p_optimal_from_counts  # noqa: E402

TRIANGLE = (3, 3, [(0, 1, 1), (1, 2, 2), (0, 2, 3)], 6)


def uniform_counts(n_qubits: int) -> dict:
    """One shot on every bitstring: what a fully depolarized run produces."""
    return {"".join(b): 1 for b in itertools.product("01", repeat=n_qubits)}


def test_fully_mixed_output_scores_only_valid_colorings():
    N, K, edges, target = TRIANGLE
    p = p_optimal_from_counts(uniform_counts(2 * N), N, K, edges, target)
    assert p == 6 / 64, f"expected 6/64 = 0.09375 (6 optimal valid colorings out of 64 bitstrings), got {p}"


def test_phantom_color_is_never_a_hit():
    N, K, edges, target = TRIANGLE
    # Node colors (3, 0, 1): color 3 does not exist for K = 3.
    # Qiskit bitstrings are big-endian; node 0 sits in the two rightmost bits.
    phantom = {"0100" + "11": 1}
    assert p_optimal_from_counts(phantom, N, K, edges, target) == 0.0, "color 3 counted as a valid color"


def test_noise_comparison_scoring():
    N, good = good_set("Triangle", "Ours (MW)")
    assert success(uniform_counts(2 * N), N, good, "binary", True) == 6 / 64
    assert success({"0100" + "11": 1}, N, good, "binary", True) == 0.0, "color 3 counted as a valid color"
    assert success(uniform_counts(3 * N), N, good, "one_hot", True) == 6 / 512
    # Node 0 one-hot 011 (two colors at once), nodes 1, 2 valid: never a coloring.
    assert success({"010" + "100" + "011": 1}, N, good, "one_hot", True) == 0.0, "invalid one-hot string counted"
    assert success({"100" + "010" + "001": 1}, N, good, "one_hot", True) == 1.0, "coloring (0, 1, 2) not counted"


if __name__ == "__main__":
    test_fully_mixed_output_scores_only_valid_colorings()
    test_phantom_color_is_never_a_hit()
    test_noise_comparison_scoring()
    print("test_noise_decoding: all passed")
