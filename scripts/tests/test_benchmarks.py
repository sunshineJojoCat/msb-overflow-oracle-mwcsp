"""The two K6 instances written out in benchmarks.py are the graphs extend_table_scaling.py draws with seeds 11 and 23.

Run: .venv/bin/python scripts/tests/test_benchmarks.py
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproducibility"))
from benchmarks import FRUSTRATED  # noqa: E402
from extend_table_scaling import random_connected_weighted_graph  # noqa: E402


def test_k6_instances_match_the_seeded_generator():
    for seed in (11, 23):
        name, N, _, edges = next(g for g in FRUSTRATED if g[0] == f"$K_6$ (seed {seed})")
        assert edges == random_connected_weighted_graph(N, 15, seed), f"{name}: weights or edge order differ from the generator"
        assert len({frozenset(e[:2]) for e in edges}) == N * (N - 1) // 2, f"{name} is not complete"


if __name__ == "__main__":
    test_k6_instances_match_the_seeded_generator()
    print("ok")
