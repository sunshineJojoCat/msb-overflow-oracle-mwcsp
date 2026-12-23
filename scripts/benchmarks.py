"""The five benchmark instances used throughout the paper. Every script imports them from here.

Each entry: (name, N vertices, K colors, [(u, v, weight), ...]).
"""
TOPOLOGIES = [
    ('Triangle',         3, 3, [(0, 1, 1), (1, 2, 2), (0, 2, 3)]),
    ('Star $S_4$',       4, 3, [(0, 1, 4), (0, 2, 2), (0, 3, 5)]),
    ('Diag Square',      4, 3, [(0, 1, 2), (1, 2, 2), (2, 3, 2), (3, 0, 2), (0, 2, 10)]),
    ('Path $P_5$',       5, 3, [(0, 1, 3), (1, 2, 7), (2, 3, 2), (3, 4, 6)]),
    ('Frustrated $K_4$', 4, 3, [(0, 1, 10), (0, 2, 10), (0, 3, 10), (1, 2, 10), (1, 3, 10), (2, 3, 2)]),
]

# Frustrated instances (no proper 3-coloring), added so that weights decide the optimum on more than one graph.
# W5: hub 0 joined to the odd 5-cycle 1-2-3-4-5 (an odd wheel needs 4 colors).
# Moser spindle: two rhombi sharing vertex 0 (triangles 0-1-2, 1-2-3 and 0-4-5, 4-5-6) plus the edge 3-6; needs 4 colors.
# K6 (seed 11, seed 23): the two N=6 graphs of the scaling table, written out here. extend_table_scaling.py draws them
# with seeds 11 and 23 (15 edges on 6 nodes, so complete), weights uniform in 1..10; the edge order is the order it
# returns, which fixes the transpiled depth. scripts/tests/test_benchmarks.py checks that the two still agree.
FRUSTRATED = [
    ('Wheel $W_5$',    6, 3, [(0, 1, 5), (0, 2, 8), (0, 3, 4), (0, 4, 10), (0, 5, 6),
                               (1, 2, 7), (2, 3, 3), (3, 4, 9), (4, 5, 2), (5, 1, 6)]),
    ('Moser spindle',  7, 3, [(0, 1, 6), (0, 2, 4), (1, 2, 9), (1, 3, 3), (2, 3, 7),
                              (0, 4, 8), (0, 5, 5), (4, 5, 2), (4, 6, 10), (5, 6, 6), (3, 6, 1)]),
    ('$K_6$ (seed 11)', 6, 3, [(0, 1, 2), (2, 4, 1), (1, 2, 3), (0, 4, 4), (3, 4, 8), (1, 5, 5), (0, 3, 1), (1, 4, 10),
                               (2, 3, 6), (0, 2, 5), (4, 5, 7), (0, 5, 2), (2, 5, 2), (1, 3, 2), (3, 5, 4)]),
    ('$K_6$ (seed 23)', 6, 3, [(0, 1, 10), (2, 4, 8), (1, 2, 3), (0, 4, 3), (3, 4, 3), (1, 5, 9), (0, 3, 6), (1, 4, 9),
                               (2, 3, 4), (4, 5, 10), (0, 2, 2), (0, 5, 2), (2, 5, 2), (1, 3, 7), (3, 5, 1)]),
]
