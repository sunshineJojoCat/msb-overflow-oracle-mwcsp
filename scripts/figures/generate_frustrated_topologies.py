import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 9,
    'axes.titlesize': 9,
    'savefig.format': 'pdf',
    'savefig.bbox': 'tight'
})

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'reproducibility'))
from frustrated_benchmarks import instances  # the instances of the frustrated table

GRAPHS = [g for g in instances() if 'K_4' not in g[0]]  # K4 is already in fig_all_topologies


def layout(name, N):
    if 'Wheel' in name:
        rim = nx.circular_layout(range(1, N))
        return {0: (0.0, 0.0), **{v: tuple(p) for v, p in rim.items()}}
    if 'Moser' in name:
        # planar drawing: rhombus 0-1-2-3 on the left, 0-4-5-6 on the right, joined by the edge 3-6
        return {0: (0, 0), 1: (-1.2, 0.9), 2: (-0.4, 1.1), 3: (-0.9, 2.0),
                4: (0.4, 1.1), 5: (1.2, 0.9), 6: (0.9, 2.0)}
    raise ValueError(f'no layout for {name}')


def draw_graph(ax, N, edges, pos):
    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_weighted_edges_from(edges)
    nx.draw(G, pos, ax=ax, with_labels=True, node_color='#A0CBE2', node_size=150, font_weight='bold', font_size=9,
            edge_color='0.35', width=0.8)
    nx.draw_networkx_edge_labels(G, pos, edge_labels={(u, v): w for u, v, w in edges}, ax=ax, font_color='red',
                                 font_weight='bold', font_size=8, rotate=False,
                                 bbox=dict(fc='white', ec='none', pad=0.2))


def draw_weight_matrix(ax, N, edges):
    # a drawing of K6 crosses at the centre and the labels collide there, so the weights are shown as a matrix
    w = {frozenset((u, v)): x for u, v, x in edges}
    ax.set_xlim(0.5, N - 0.5)
    ax.set_ylim(N - 1.5, -1.3)
    ax.set_aspect('equal')
    ax.axis('off')
    for i in range(N - 1):
        ax.text(0.15, i, str(i), ha='center', va='center', fontweight='bold')
        for j in range(i + 1, N):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc='white', ec='0.6', lw=0.6))
            ax.text(j, i, str(w[frozenset((i, j))]), ha='center', va='center', color='red', fontweight='bold', fontsize=8)
    for j in range(1, N):
        ax.text(j, -0.85, str(j), ha='center', va='center', fontweight='bold')


fig, axes = plt.subplots(1, len(GRAPHS), figsize=(6.9, 2.2))
for ax, (name, N, _, edges) in zip(axes, GRAPHS):
    if len(edges) == N * (N - 1) // 2:
        draw_weight_matrix(ax, N, edges)
    else:
        draw_graph(ax, N, edges, layout(name, N))
    ax.set_title(f'{name}\n(N={N}, E={len(edges)})')

plt.tight_layout()
out = HERE / 'fig_frustrated_topologies.pdf'
plt.savefig(out)
print(f"Successfully generated {out}")
