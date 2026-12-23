import matplotlib.pyplot as plt
import networkx as nx

# Rendered at the true double-column on-page width (~6.9 in) and exported as a
# vector PDF so \includegraphics does not down-scale the figure (which had
# previously shrunk all labels to ~half their nominal size). See the companion
# note in generate_all_figures.py.
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 9,
    'axes.titlesize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.format': 'pdf',
    'savefig.bbox': 'tight'
})

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks import TOPOLOGIES  # the weights every script uses

fig, axes = plt.subplots(1, 5, figsize=(6.9, 2.2))
node_color = '#A0CBE2'
TITLES = ['Weighted Triangle', 'Heavy Star $S_4$', 'Diagonal Square', 'Path $P_5$', 'Frustrated $K_4$']

for ax, title, (_, N, _, edges) in zip(axes, TITLES, TOPOLOGIES):
    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_weighted_edges_from(edges)
    if 'Triangle' in title or 'Star' in title:
        pos = nx.spring_layout(G, seed=42)
    elif 'Path' in title:
        pos = {i: (i, i) for i in range(N)}  # uniform diagonal: equal spacing, every edge visible
    else:
        pos = nx.circular_layout(G)
    labels = {(u, v): w for u, v, w in edges}
    nx.draw(G, pos, ax=ax, with_labels=True, node_color=node_color, node_size=150, font_weight='bold', font_size=9)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=labels, ax=ax, font_color='red', font_weight='bold', font_size=8,
                                 label_pos=0.3 if 'K_4' in title else 0.5, rotate=False)
    ax.set_title(f'{title}\n(N={N}, E={len(edges)})')

plt.tight_layout()
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(script_dir, 'fig_all_topologies.pdf')
plt.savefig(output_path)
print(f"Successfully generated {output_path}")
