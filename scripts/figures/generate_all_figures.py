#!/usr/bin/env python3
"""
Generate ALL publication figures for the IEEE TQE Manuscript.
Run: python generate_all_figures.py
Requires: matplotlib, numpy, networkx, qiskit, qiskit_aer
"""
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import networkx as nx
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

SEED = 2026  # fixed transpiler/simulator seed so every rerun gives identical numbers

# Try importing Qiskit for circuit figures
try:
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
    from qiskit_aer import AerSimulator
    HAS_QISKIT = True
except ImportError:
    HAS_QISKIT = False
    print("WARNING: Qiskit not found. Circuit diagrams and simulation figures will use mock data.")

# ============================================================
# IEEE-quality plot configuration
# ============================================================
# NOTE ON LEGIBILITY (IEEE TQE resubmission fix):
# Figures are now rendered at their true on-page width (single column ~3.36 in,
# double column ~6.9 in for the dense figures) so that the vector PDF is NOT
# scaled down by \includegraphics. With the scale factor at ~1, the nominal
# point sizes below print at face value, keeping all labels at >= ~8 pt
# (comparable to the figure-caption font). All figures are exported as vector
# PDF rather than bitmap PNG.
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'legend.fontsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.format': 'pdf',
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

# ============================================================
# FIGURE 1: Before & After Circuit Comparison
# ============================================================
def generate_fig1_before_after():
    print("[1/9] Generating Before & After Circuit Comparison...")
    fig = plt.figure(figsize=(6.9, 5.8))  # IEEE double-column width
    grid = fig.add_gridspec(2, 2)
    ax1, ax2, ax3 = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])

    # --- LEFT: Traditional Oracle ---
    ax1.set_xlim(0, 10); ax1.set_ylim(-1.1, 6)
    ax1.set_title("(a) Traditional Exact-Match Oracle", fontsize=10, fontweight='bold')
    ax1.axis('off')

    # Qubit lines
    labels = ['$|node_0\\rangle$', '$|node_1\\rangle$', '$|score\\rangle$', '$|phase\\rangle$']
    y_positions = [5, 4, 2, 0.8]
    for y, lbl in zip(y_positions, labels):
        ax1.plot([1.5, 9], [y, y], 'k-', linewidth=0.8, zorder=0.5)
        ax1.text(0.1, y, lbl, fontsize=8, va='center', fontfamily='serif')

    # Hadamard blocks
    for y in [5, 4]:
        ax1.add_patch(FancyBboxPatch((1.8, y-0.25), 0.6, 0.5, boxstyle="round,pad=0.05", fc='#B3E5FC', ec='black', lw=1))
        ax1.text(2.1, y, 'H', fontsize=9, ha='center', va='center', fontweight='bold')

    # Collision checker
    ax1.add_patch(FancyBboxPatch((3.0, 0.5), 1.2, 5.0, boxstyle="round,pad=0.05", fc='#C8E6C9', ec='#2E7D32', lw=1.5))
    ax1.text(3.6, 3.0, 'Edge\nCheck', fontsize=8, ha='center', va='center', fontweight='bold')

    # Adder block
    ax1.add_patch(FancyBboxPatch((4.6, 0.5), 1.0, 5.0, boxstyle="round,pad=0.05", fc='#FFF9C4', ec='#F57F17', lw=1.5))
    ax1.text(5.1, 3.0, 'Adder', fontsize=8, ha='center', va='center', fontweight='bold')

    # MASSIVE MCX block (the problem)
    ax1.add_patch(FancyBboxPatch((6.0, 0.5), 1.8, 5.0, boxstyle="round,pad=0.05", fc='#FFCDD2', ec='#C62828', lw=2.5))
    ax1.text(6.9, 3.5, '$S$-qubit\nMCX', fontsize=9, ha='center', va='center', fontweight='bold', color='#C62828')

    # Uncompute
    ax1.add_patch(FancyBboxPatch((8.2, 0.5), 0.6, 5.0, boxstyle="round,pad=0.05", fc='#E0E0E0', ec='gray', lw=1))
    ax1.text(8.5, 3.0, 'Uncompute', fontsize=8, ha='center', va='center', rotation=90)

    # --- RIGHT: Proposed Oracle ---
    ax2.set_xlim(0, 10); ax2.set_ylim(-1.1, 6)
    ax2.set_title("(b) MSB-Overflow Oracle", fontsize=10, fontweight='bold')
    ax2.axis('off')

    labels2 = ['$|node_0\\rangle$', '$|node_1\\rangle$', '$|score\\rangle$', '$|msb\\rangle$', '$|phase\\rangle$']
    y_pos2 = [5, 4, 2.5, 1.3, 0.5]
    for y, lbl in zip(y_pos2, labels2):
        ax2.plot([1.8, 9], [y, y], 'k-', linewidth=0.8, zorder=0.5)
        ax2.text(0.1, y, lbl, fontsize=8, va='center', fontfamily='serif')

    # State preparation
    for y in [5, 4]:
        ax2.add_patch(FancyBboxPatch((2.0, y-0.25), 0.8, 0.5, boxstyle="round,pad=0.05", fc='#E1BEE7', ec='#6A1B9A', lw=1))
        ax2.text(2.4, y, '$\\mathcal{A}$', fontsize=9, ha='center', va='center', fontweight='bold')

    # Offset init (X gates on score)
    ax2.add_patch(FancyBboxPatch((3.3, 2.25), 0.5, 0.5, boxstyle="round,pad=0.05", fc='#BBDEFB', ec='#1565C0', lw=1))
    ax2.text(3.55, 2.5, '$X$', fontsize=8, ha='center', va='center', fontweight='bold')
    ax2.text(3.55, 2.9, 'Offset', fontsize=7, ha='center', va='bottom', color='#1565C0', fontweight='bold')

    # Edge Check
    ax2.add_patch(FancyBboxPatch((4.2, 0.2), 1.0, 5.3, boxstyle="round,pad=0.05", fc='#C8E6C9', ec='#2E7D32', lw=1.5))
    ax2.text(4.7, 3.0, 'Edge\nCheck', fontsize=8, ha='center', va='center', fontweight='bold')

    # Adder
    ax2.add_patch(FancyBboxPatch((5.5, 0.2), 0.8, 5.3, boxstyle="round,pad=0.05", fc='#FFF9C4', ec='#F57F17', lw=1.5))
    ax2.text(5.9, 3.0, 'Adder', fontsize=8, ha='center', va='center', fontweight='bold', rotation=90)

    # SINGLE CNOT (the solution!)
    ax2.plot(7.0, 1.3, 'o', markersize=10, color='#1B5E20', markerfacecolor='#1B5E20')  # control dot
    ax2.plot([7.0, 7.0], [1.3, 0.5], '-', color='#1B5E20', lw=2)  # vertical line
    ax2.plot(7.0, 0.5, 'o', markersize=14, color='#1B5E20', markerfacecolor='white', markeredgewidth=2)  # target
    ax2.plot([6.86, 7.14], [0.5, 0.5], '-', color='#1B5E20', lw=2)  # plus horizontal
    ax2.plot([7.0, 7.0], [0.36, 0.64], '-', color='#1B5E20', lw=2)  # plus vertical

    ax2.text(7.0, -0.2, 'Single CNOT, $\\mathcal{O}(1)$', fontsize=8, fontweight='bold', color='#1B5E20', ha='center', va='top',
             bbox=dict(boxstyle='round,pad=0.3', fc='#E8F5E9', ec='#1B5E20'))

    # Uncompute
    ax2.add_patch(FancyBboxPatch((7.8, 0.2), 0.8, 5.3, boxstyle="round,pad=0.05", fc='#E0E0E0', ec='gray', lw=1))
    ax2.text(8.2, 3.0, 'Uncompute', fontsize=8, ha='center', va='center', rotation=90)

    # --- BOTTOM: the design Section V-E recommends (comparator="carry" in weighted_ablation.py) ---
    ax3.set_xlim(0, 20); ax3.set_ylim(-1.1, 6)  # twice the width of (a) and (b), so gates keep their size
    ax3.set_title("(c) Recommended Design: Ripple-Carry Comparator", fontsize=10, fontweight='bold')
    ax3.axis('off')

    labels3 = ['$|node_0\\rangle$', '$|node_1\\rangle$', '$|score\\rangle$', '$|const\\rangle$', '$|carry\\rangle$',
               '$|phase\\rangle$']
    y_pos3 = [5.4, 4.6, 3.7, 2.4, 1.4, 0.6]
    y_score, y_const, y_carry, y_phase = y_pos3[2:]
    for y, lbl in zip(y_pos3, labels3):
        ax3.plot([1.8, 15.6], [y, y], 'k-', linewidth=0.8, zorder=0.5)
        ax3.text(0.1, y, lbl, fontsize=8, va='center', fontfamily='serif')

    for y in y_pos3[:2]:
        ax3.add_patch(FancyBboxPatch((2.0, y-0.25), 0.8, 0.5, boxstyle="round,pad=0.05", fc='#E1BEE7', ec='#6A1B9A', lw=1))
        ax3.text(2.4, y, '$\\mathcal{A}$', fontsize=9, ha='center', va='center', fontweight='bold')

    ax3.add_patch(FancyBboxPatch((3.3, 0.3), 1.0, 5.2, boxstyle="round,pad=0.05", fc='#C8E6C9', ec='#2E7D32', lw=1.5))
    ax3.text(3.8, 3.0, 'Edge\nCheck', fontsize=8, ha='center', va='center', fontweight='bold')
    ax3.add_patch(FancyBboxPatch((4.7, 0.3), 0.8, 5.2, boxstyle="round,pad=0.05", fc='#FFF9C4', ec='#F57F17', lw=1.5))
    ax3.text(5.1, 3.0, 'Adder', fontsize=8, ha='center', va='center', fontweight='bold', rotation=90)

    def const_x(x):
        ax3.add_patch(FancyBboxPatch((x, y_const-0.3), 0.9, 0.6, boxstyle="round,pad=0.05", fc='#BBDEFB', ec='#1565C0', lw=1))
        ax3.text(x + 0.45, y_const, 'Const\n$X$', fontsize=8, ha='center', va='center', fontweight='bold')

    def maj_chain(x, label):
        ax3.add_patch(FancyBboxPatch((x, y_carry-0.3), 1.4, y_score - y_carry + 0.6, boxstyle="round,pad=0.05",
                                     fc='#FFE0B2', ec='#E65100', lw=1.5))
        ax3.text(x + 0.7, (y_score + y_carry) / 2, label, fontsize=8, ha='center', va='center', fontweight='bold')

    const_x(6.0)
    maj_chain(7.3, 'MAJ\nchain')
    _draw_cnot(ax3, y_const, y_phase, 9.75, color='#1B5E20')
    maj_chain(10.9, 'MAJ\nchain$^{-1}$')
    const_x(12.7)

    ax3.add_patch(FancyBboxPatch((14.0, 0.3), 0.8, 5.2, boxstyle="round,pad=0.05", fc='#E0E0E0', ec='gray', lw=1))
    ax3.text(14.4, 3.0, 'Uncompute', fontsize=8, ha='center', va='center', rotation=90)

    ax3.text(6.45, y_const + 0.42, '$2^{S-1}-T$', fontsize=8, ha='center', va='bottom', color='#1565C0')
    ax3.text(9.75, 0.25, 'Control: carry-out,\n$=1$ iff $\\sigma \\geq T$', fontsize=8, fontweight='bold', color='#1B5E20',
             ha='center', va='top', bbox=dict(boxstyle='round,pad=0.3', fc='#E8F5E9', ec='#1B5E20'))
    ax3.text(16.4, 3.0, '$|score\\rangle$ has $S-1$ bits:\nno overflow bit, so\nevery addition is\none bit narrower',
             fontsize=8, va='center')

    plt.tight_layout()
    plt.savefig('fig_before_after.pdf')
    plt.close()
    print("   -> fig_before_after.pdf saved.")


# ============================================================
# FIGURE 2: Space-Time Pareto Frontier
# ============================================================
def generate_fig2_pareto():
    print("[2/9] Generating Space-Time Pareto Frontier...")
    fig, ax = plt.subplots(figsize=(3.5, 3.2))

    # Data for Frustrated K4 (from Table 2)
    data = [
        ('Min Width',  14, 2217, 's', '#1565C0'),
        ('Min Depth',  20, 385,  '^', '#C62828'),
        ('Balanced',   17, 1289, '*', '#2E7D32'),
    ]

    for name, q, d, marker, color in data:
        ms = 14 if name == 'Balanced' else 9
        zorder = 10 if name == 'Balanced' else 5
        ax.scatter(q, d, s=ms**2, marker=marker, c=color,
                  edgecolors='black', linewidth=0.8, zorder=zorder, label=name)

    # Pareto frontier line
    pts = sorted([(14, 2217), (17, 1289), (20, 385)])
    ax.plot([p[0] for p in pts], [p[1] for p in pts], '--', color='gray', alpha=0.4, lw=1)

    # Annotations — positioned to avoid all overlaps
    ax.annotate('Min Width\n(fewest qubits)', xy=(14, 2217),
               xytext=(16.5, 2350), fontsize=8, ha='center',
               arrowprops=dict(arrowstyle='->', lw=0.8, color='#1565C0'),
               color='#1565C0', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#1565C0', alpha=0.8))

    ax.annotate('Min Depth\n(shallowest)', xy=(20, 385),
               xytext=(17.8, 150), fontsize=8, ha='center',
               arrowprops=dict(arrowstyle='->', lw=0.8, color='#C62828'),
               color='#C62828', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#C62828', alpha=0.8))

    ax.annotate('Balanced\n(sweet spot)', xy=(17, 1289),
               xytext=(13.5, 1050), fontsize=8, ha='center',
               arrowprops=dict(arrowstyle='->', lw=1.0, color='#2E7D32'),
               color='#2E7D32', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.2', fc='#E8F5E9', ec='#2E7D32', alpha=0.9))

    ax.set_xlabel('Qubit Width', fontweight='bold')
    ax.set_ylabel('Transpiled Circuit Depth', fontweight='bold')
    ax.set_title('Frustrated $K_4$: Space-Time Trade-off', fontsize=10, fontweight='bold')
    ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(12.5, 22)
    ax.set_ylim(-50, 2600)

    plt.tight_layout()
    plt.savefig('fig_pareto.pdf')
    plt.close()
    print("   -> fig_pareto.pdf saved.")


def _decode(bits, N, q):
    """Qiskit bit string (node N-1 first, q bits per node) -> color of each node."""
    return [int(bits[len(bits) - (u + 1) * q: len(bits) - u * q], 2) for u in range(N)]


def _score(c, N, K, edges):
    cols = c if isinstance(c, list) else [(c // K ** u) % K for u in range(N)]
    return sum(w for u, v, w in edges if cols[u] != cols[v])


# ============================================================
# FIGURE 3: Measurement Probability Histogram
# ============================================================
def generate_fig3_measurement():
    """Exact outcome distribution of the Min Width oracle on the Frustrated K4 benchmark at its optimal R."""
    import sys
    from pathlib import Path
    from qiskit.quantum_info import Statevector
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here.parent), str(here.parent / "reproducibility")]
    from benchmarks import TOPOLOGIES
    from variant_resources import without_measurements
    from verify_table2 import classical_best_score, create_min_width_oracle

    print("[3/9] Generating Measurement Probability Histogram...")
    name, N, K, edges = next(t for t in TOPOLOGIES if "K_4" in t[0])
    T = classical_best_score(N, K, edges)
    q = math.ceil(math.log2(K))
    colorings = range(K ** N)
    n_opt = sum(1 for c in colorings if _score(c, N, K, edges) == T)
    R = math.floor(math.pi / 4 * math.sqrt(K ** N / n_opt))
    qc = create_min_width_oracle(N, K, edges, T, R)
    probs_all = Statevector(without_measurements(qc)).probabilities_dict(qargs=list(range(N * q)))
    top = sorted(probs_all.items(), key=lambda kv: -kv[1])[:25]
    states = [s for s, _ in top]
    probs = [p for _, p in top]
    optimal = [_score(_decode(s, N, q), N, K, edges) == T for s in states]
    p_opt = sum(p for s, p in probs_all.items() if _score(_decode(s, N, q), N, K, edges) == T)
    print(f"   {name}: T={T}, |S*|={n_opt}, R={R}, P(optimal)={p_opt:.4f}")

    fig, ax = plt.subplots(figsize=(6.9, 2.8))

    colors = ['#1B5E20' if o else '#BBDEFB' for o in optimal]
    edge_colors = ['#1B5E20' if o else '#64B5F6' for o in optimal]

    bars = ax.bar(range(len(states)), probs, color=colors, edgecolor=edge_colors, linewidth=0.5)

    # Uniform baseline
    K_N = K ** N
    ax.axhline(y=1/K_N, color='red', linestyle='--', linewidth=1, alpha=0.7, label=f'Uniform $1/K^N = 1/{K_N}$')

    ax.set_xlabel('Measurement Outcome (Top 25 States)', fontweight='bold')
    ax.set_ylabel('Probability', fontweight='bold')
    ax.set_title(f'Grover Measurement Distribution: Frustrated $K_4$ ($K\\!=\\!{K}$, {R} iterations)', fontsize=10, fontweight='bold')
    ax.set_xticks(range(len(states)))
    ax.set_xticklabels(states, rotation=75, fontsize=8, fontfamily='monospace')

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#1B5E20', label='Target optimal states'),
        mpatches.Patch(facecolor='#BBDEFB', edgecolor='#64B5F6', label='Non-optimal states'),
        Line2D([0], [0], color='red', linestyle='--', label=f'Uniform baseline ($1/{K_N}$)')
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc='upper right')
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_measurement.pdf')
    plt.close()
    print("   -> fig_measurement.pdf saved.")


# ============================================================
# FIGURE 4: IBM Heavy-Hex Mapping
# ============================================================
def generate_fig4_heavy_hex():
    print("[4/9] Generating IBM Heavy-Hex Mapping...")
    fig, ax = plt.subplots(figsize=(3.5, 3.5))

    # Build a simplified Heavy-Hex lattice (3x3 section)
    G = nx.Graph()
    # Heavy-hex: hexagonal grid with extra "bridge" qubits
    # Row 0 (data qubits)
    row0 = [(0, 2), (2, 2), (4, 2), (6, 2)]
    # Row 1 (bridge qubits between rows)
    row_bridge_01 = [(1, 1.5), (3, 1.5), (5, 1.5)]
    # Row 1 data
    row1 = [(0, 1), (2, 1), (4, 1), (6, 1)]
    # Row 2 bridge
    row_bridge_12 = [(1, 0.5), (3, 0.5), (5, 0.5)]
    # Row 2 data
    row2 = [(0, 0), (2, 0), (4, 0), (6, 0)]

    all_nodes = row0 + row_bridge_01 + row1 + row_bridge_12 + row2
    pos = {}
    for i, (x, y) in enumerate(all_nodes):
        G.add_node(i)
        pos[i] = (x, y)

    # Edges (nearest-neighbor in heavy-hex)
    hex_edges = [
        (0,1),(1,2),(2,3),  # row0 horizontal
        (0,4),(2,5),(4,6),  # row0-bridge
        (4,7),(5,8),(6,9),  # bridge-row1
        (7,8),(8,9),(9,10), # row1 horizontal
        (7,11),(9,12),(10,13), # row1-bridge
        (11,14),(12,15),(13,16), # bridge-row2
        (14,15),(15,16),(16,17), # row2 horizontal
    ]
    G.add_edges_from(hex_edges)

    # Draw the lattice
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#BDBDBD', width=1.5, alpha=0.6)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=200, node_color='#ECEFF1', edgecolors='#78909C', linewidths=1)

    # Overlay S4 mapping: node 0 (hub) -> qubit 8, nodes 1,2,3 -> qubits 5, 9, 12
    s4_mapping = {8: '$v_0$ (hub)', 5: '$v_1$', 9: '$v_2$', 12: '$v_3$'}
    s4_qubits = list(s4_mapping.keys())
    s4_colors = ['#E53935' if q == 8 else '#1E88E5' for q in s4_qubits]

    nx.draw_networkx_nodes(G, pos, nodelist=s4_qubits, ax=ax,
                          node_size=350, node_color=s4_colors, edgecolors='black', linewidths=1.5)

    for q, label in s4_mapping.items():
        offset = (0.3, 0.25) if q != 12 else (0.3, -0.25)
        ax.annotate(label, xy=pos[q], xytext=(pos[q][0]+offset[0], pos[q][1]+offset[1]),
                   fontsize=8, fontweight='bold',
                   arrowprops=dict(arrowstyle='->', lw=0.8),
                   bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='gray', alpha=0.9))

    # Draw SWAP paths
    swap_paths = [(5, 8), (8, 9), (9, 12)]
    nx.draw_networkx_edges(G, pos, edgelist=swap_paths, ax=ax,
                          edge_color='#E53935', width=2.5, style='dashed', alpha=0.8)

    ax.set_title('Heavy Star $S_4$ Mapped onto\nIBM Heavy-Hex Lattice', fontsize=10, fontweight='bold')
    ax.axis('off')

    # Legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#E53935', markersize=10, markeredgecolor='black', label='Hub node'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#1E88E5', markersize=10, markeredgecolor='black', label='Leaf nodes'),
        Line2D([0], [0], color='#E53935', linestyle='--', lw=2, label='SWAP routes'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#ECEFF1', markersize=8, markeredgecolor='#78909C', label='Idle qubits'),
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc='lower left', framealpha=0.9)

    plt.tight_layout()
    plt.savefig('fig_heavy_hex.pdf')
    plt.close()
    print("   -> fig_heavy_hex.pdf saved.")


# ============================================================
# FIGURE 5: Asymptotic Scaling
# ============================================================
def _draw_gate(ax, x, y, label, color='#BBDEFB', w=0.5, h=0.5, fontsize=9, ec='black'):
    """Draw a gate box at position (x,y)."""
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h,
                 boxstyle="round,pad=0.04", fc=color, ec=ec, lw=1))
    ax.text(x, y, label, fontsize=fontsize, ha='center', va='center', fontweight='bold')

def _draw_cnot(ax, ctrl_y, tgt_y, x, color='black'):
    """Draw a CNOT gate: control dot + target circle."""
    ax.plot(x, ctrl_y, 'o', markersize=6, color=color, markerfacecolor=color, zorder=5)
    ax.plot([x, x], [ctrl_y, tgt_y], '-', color=color, lw=1.2, zorder=4)
    ax.plot(x, tgt_y, 'o', markersize=12, color=color, markerfacecolor='white', markeredgewidth=1.5, zorder=5)
    ax.plot([x-0.08, x+0.08], [tgt_y, tgt_y], '-', color=color, lw=1.5, zorder=6)
    ax.plot([x, x], [tgt_y-0.08, tgt_y+0.08], '-', color=color, lw=1.5, zorder=6)

def _draw_toffoli(ax, ctrl_ys, tgt_y, x, color='black'):
    """Draw a multi-controlled X (MCX/Toffoli)."""
    for cy in ctrl_ys:
        ax.plot(x, cy, 'o', markersize=6, color=color, markerfacecolor=color, zorder=5)
    all_ys = ctrl_ys + [tgt_y]
    ax.plot([x, x], [min(all_ys), max(all_ys)], '-', color=color, lw=1.2, zorder=4)
    ax.plot(x, tgt_y, 'o', markersize=12, color=color, markerfacecolor='white', markeredgewidth=1.5, zorder=5)
    ax.plot([x-0.08, x+0.08], [tgt_y, tgt_y], '-', color=color, lw=1.5, zorder=6)
    ax.plot([x, x], [tgt_y-0.08, tgt_y+0.08], '-', color=color, lw=1.5, zorder=6)

def _draw_barrier(ax, x, y_min, y_max, label=None):
    """Draw a dashed barrier line."""
    ax.plot([x, x], [y_min - 0.15, y_max + 0.15], '--', color='gray', lw=0.8, alpha=0.6)
    if label:
        ax.text(x, y_max + 0.3, label, fontsize=8, ha='center', color='gray', style='italic')

# ============================================================
# CIRCUIT WALKTHROUGH FIGURES (Pure Matplotlib)
# ============================================================
def generate_circuit_walkthrough_figs():
    # --- Fig 6: State Preparation for K=3 on 2 qubits ---
    print("[6/9] Generating State Prep circuit diagram...")
    fig, ax = plt.subplots(figsize=(4.1, 1.3))
    ax.set_xlim(-0.5, 9.0); ax.set_ylim(0.05, 1.8)
    ax.axis('off')

    qubits = {1.2: '$q_0$', 0.4: '$q_1$'}
    for y, lbl in qubits.items():
        ax.plot([-0.1, 5.7], [y, y], 'k-', lw=0.8, zorder=0.5)
        ax.text(-0.45, y, lbl, fontsize=9, va='center', fontfamily='serif')
    ax.text(4.2, 1.65, 'State Preparation: $K=3$, $q=2$', fontsize=10, ha='center', fontweight='bold')

    # Faithful K=3 instance of Algorithm 1 (Shukla-Vedula): X - Ry(theta0) - X - CH - X.
    # The construction acts on q1 = q_{l_1}; theta0 = -2 arccos sqrt(1/3).
    # leading X on q1  (the X applied to set-bit positions l[1:] in the general construction)
    _draw_gate(ax, 1.0, 0.4, 'X', color='#FFCDD2', fontsize=9)
    # Ry(theta0) on q1
    _draw_gate(ax, 2.0, 0.4, '$R_y(\\theta_0)$', color='#E1BEE7', w=0.95, fontsize=8)
    # X on q1 (opens the anti-control for the controlled-H)
    _draw_gate(ax, 3.0, 0.4, 'X', color='#FFCDD2', fontsize=9)
    # Controlled-H: q1 controls q0 (on |0> via the surrounding X gates)
    ax.plot(4.0, 0.4, 'o', markersize=6, color='black', markerfacecolor='black', zorder=5)
    ax.plot([4.0, 4.0], [0.4, 1.2 - 0.29], '-', color='black', lw=1.2, zorder=4)  # stops at the H box
    _draw_gate(ax, 4.0, 1.2, 'H', color='#B3E5FC', fontsize=9)
    # X on q1 (closes the anti-control)
    _draw_gate(ax, 5.0, 0.4, 'X', color='#FFCDD2', fontsize=9)

    # Output annotation
    ax.annotate('$\\frac{1}{\\sqrt{3}}(|00\\rangle+|01\\rangle+|10\\rangle)$',
               xy=(5.95, 0.8), fontsize=8, ha='left', va='center',
               bbox=dict(boxstyle='round,pad=0.3', fc='#E8F5E9', ec='#2E7D32', alpha=0.9))

    plt.tight_layout()
    plt.savefig('fig_circuit_state_prep.pdf')
    plt.close()
    print("   -> fig_circuit_state_prep.pdf saved.")

    # --- Fig 7: Edge Collision Checker ---
    print("[7/9] Generating Edge Collision Checker circuit...")
    fig, ax = plt.subplots(figsize=(6.9, 3.0))
    ax.set_xlim(-0.8, 9.5); ax.set_ylim(-0.5, 3.2)
    ax.axis('off')

    wires = {2.6: '$u_0$', 1.8: '$u_1$', 1.0: '$v_0$', 0.2: '$v_1$', -0.2: '', 2.99: ''}
    wire_ys = [2.6, 1.8, 1.0, 0.2]
    ans_y = -0.2
    for y in wire_ys:
        ax.plot([-0.3, 9.0], [y, y], 'k-', lw=0.8, zorder=0.5)
    ax.plot([-0.3, 9.0], [ans_y, ans_y], 'k-', lw=0.8, zorder=0.5)
    labels_y = {'$u_0$': 2.6, '$u_1$': 1.8, '$v_0$': 1.0, '$v_1$': 0.2, '$ans$': ans_y}
    for lbl, y in labels_y.items():
        ax.text(-0.75, y, lbl, fontsize=9, va='center', fontfamily='serif')
    ax.text(4.0, 3.1, 'Edge Collision Evaluation: $C(u) \\neq C(v)$', fontsize=10, ha='center', fontweight='bold')

    # Step 1: CX u0->v0
    _draw_cnot(ax, 2.6, 1.0, 0.5)
    # Step 2: X on v0
    _draw_gate(ax, 1.2, 1.0, 'X', color='#FFCDD2', fontsize=9)
    # Step 3: CX u1->v1
    _draw_cnot(ax, 1.8, 0.2, 2.0)
    # Step 4: X on v1
    _draw_gate(ax, 2.7, 0.2, 'X', color='#FFCDD2', fontsize=9)
    # Step 5: Toffoli v0,v1 -> ans
    _draw_toffoli(ax, [1.0, 0.2], ans_y, 3.5, color='#1565C0')
    # Barrier
    _draw_barrier(ax, 4.3, ans_y, 2.6, 'uncompute')
    # Step 6: X on v1 (uncompute)
    _draw_gate(ax, 5.0, 0.2, 'X', color='#FFCDD2', fontsize=9)
    # Step 7: CX u1->v1 (uncompute)
    _draw_cnot(ax, 1.8, 0.2, 5.7)
    # Step 8: X on v0 (uncompute)
    _draw_gate(ax, 6.4, 1.0, 'X', color='#FFCDD2', fontsize=9)
    # Step 9: CX u0->v0 (uncompute)
    _draw_cnot(ax, 2.6, 1.0, 7.1)
    # Step 10: X on ans (flip logic)
    _draw_gate(ax, 8.0, ans_y, 'X', color='#C8E6C9', fontsize=9, ec='#2E7D32')

    ax.annotate('$|ans\\rangle = |1\\rangle$ iff\n$C(u) \\neq C(v)$', xy=(8.5, -0.2),
               xytext=(8.5, 0.7), fontsize=8, ha='center', fontweight='bold', color='#2E7D32',
               arrowprops=dict(arrowstyle='->', color='#2E7D32'),
               bbox=dict(boxstyle='round,pad=0.2', fc='#E8F5E9', ec='#2E7D32'))

    plt.tight_layout()
    plt.savefig('fig_circuit_edge_check.pdf')
    plt.close()
    print("   -> fig_circuit_edge_check.pdf saved.")

    # --- Fig 8: controlled incrementer adder (adding w=3); tests/test_adder_figure.py checks it against add_constant ---
    print("[8/9] Generating controlled incrementer adder circuit...")
    fig, ax = plt.subplots(figsize=(6.9, 3.4))
    ax.set_xlim(-1.1, 9.0); ax.set_ylim(-0.8, 3.9)
    ax.axis('off')

    adder_wires = {2.8: '$ans$', 2.0: '$s_0$', 1.2: '$s_1$', 0.4: '$s_2$', -0.4: '$s_3$ (MSB)'}
    for y, lbl in adder_wires.items():
        ax.plot([0.1, 8.5], [y, y], 'k-', lw=0.8, zorder=0.5)
        ax.text(0.0, y, lbl, fontsize=8, ha='right', va='center', fontfamily='serif')
    ax.text(4.0, 3.75, 'Controlled Add $w=3$ ($11_2$): Bit 0 + Bit 1', fontsize=10, ha='center', fontweight='bold')

    # Incrementor for bit 0 (add 1 starting from s0): ans controls cascade on s0,s1,s2,s3
    ax.add_patch(FancyBboxPatch((0.5, -0.6), 3.0, 3.6, boxstyle="round,pad=0.08",
                 fc='#FFF9C4', ec='#F57F17', lw=1.5, alpha=0.3))
    ax.text(2.0, 3.2, 'Inc from $s_0$', fontsize=10, ha='center', va='bottom', color='#F57F17', fontweight='bold')

    # MCX: ans,s0,s1,s2 -> s3
    _draw_toffoli(ax, [2.8, 2.0, 1.2, 0.4], -0.4, 1.0, color='#E65100')
    # MCX: ans,s0,s1 -> s2
    _draw_toffoli(ax, [2.8, 2.0, 1.2], 0.4, 1.8, color='#E65100')
    # Toffoli: ans,s0 -> s1
    _draw_toffoli(ax, [2.8, 2.0], 1.2, 2.6, color='#E65100')
    # CNOT: ans -> s0
    _draw_cnot(ax, 2.8, 2.0, 3.2)

    # Incrementor for bit 1 (add 1 starting from s1): ans controls cascade on s1,s2,s3
    ax.add_patch(FancyBboxPatch((4.5, -0.6), 2.8, 3.6, boxstyle="round,pad=0.08",
                 fc='#E3F2FD', ec='#1565C0', lw=1.5, alpha=0.3))
    ax.text(5.9, 3.2, 'Inc from $s_1$', fontsize=10, ha='center', va='bottom', color='#1565C0', fontweight='bold')

    # MCX: ans,s1,s2 -> s3
    _draw_toffoli(ax, [2.8, 1.2, 0.4], -0.4, 5.2, color='#1565C0')
    # Toffoli: ans,s1 -> s2
    _draw_toffoli(ax, [2.8, 1.2], 0.4, 6.0, color='#1565C0')
    # CNOT: ans -> s1
    _draw_cnot(ax, 2.8, 1.2, 6.8)

    plt.tight_layout()
    plt.savefig('fig_circuit_adder.pdf')
    plt.close()
    print("   -> fig_circuit_adder.pdf saved.")

    # --- Fig 9: Overflow Detection & Phase Kickback ---
    print("[9/9] Generating Overflow Detection circuit...")
    fig, ax = plt.subplots(figsize=(6.9, 3.0))
    ax.set_xlim(-1.0, 8.0); ax.set_ylim(-0.8, 3.0)
    ax.axis('off')

    of_wires = {2.4: '$s_0$', 1.6: '$s_1$', 0.8: '$s_2$', 0.0: '$s_{MSB}$ (flag)', -0.5: '$|-\\rangle$ (phase)'}
    for y, lbl in of_wires.items():
        ax.plot([-0.3, 7.5], [y, y], 'k-', lw=0.8, zorder=0.5)
        ax.text(-1.0, y, lbl, fontsize=8, va='center', fontfamily='serif')
    ax.text(3.5, 2.8, 'MSB Overflow Detection & Phase Kickback', fontsize=10, ha='center', fontweight='bold')

    # Offset init for the Weighted Triangle (S = 4, T = 6): Offset = 2^3 - 6 = 2 = 0010_2, one X on s1
    _draw_gate(ax, 0.5, 1.6, 'X', color='#BBDEFB', ec='#1565C0', fontsize=9)
    ax.annotate('Offset = 2\n($0010_2$)', xy=(0.5, 1.6), xytext=(0.5, -0.8),
               fontsize=8, ha='center', color='#1565C0',
               bbox=dict(boxstyle='round,pad=0.2', fc='#E3F2FD', ec='#1565C0'))

    # Barrier: Offset Init
    _draw_barrier(ax, 1.3, -0.5, 2.4, 'Offset Init')

    # Adder blocks placeholder
    ax.add_patch(FancyBboxPatch((1.8, -0.7), 2.0, 3.3, boxstyle="round,pad=0.08",
                 fc='#FFF9C4', ec='#F57F17', lw=1.5, alpha=0.4))
    ax.text(2.8, 1.0, 'Edge Checks\n+\nAdders\n($\\forall e \\in E$)', fontsize=8, ha='center', va='center',
            fontweight='bold', color='#F57F17',
            bbox=dict(boxstyle='round,pad=0.25', fc='#FFF9C4', ec='none'))

    # Barrier
    _draw_barrier(ax, 4.2, -0.5, 2.4)

    # THE KEY: Single CNOT from MSB to phase
    _draw_cnot(ax, 0.0, -0.5, 5.0)
    ax.annotate('Single CNOT', xy=(5.0, -0.25),
               xytext=(5.0, 1.7), fontsize=8, ha='center', fontweight='bold', color='#1B5E20',
               arrowprops=dict(arrowstyle='->', color='#1B5E20', lw=1.5),
               bbox=dict(boxstyle='round,pad=0.3', fc='#E8F5E9', ec='#1B5E20'))

    # Barrier (label omitted; the figure title already names this stage)
    _draw_barrier(ax, 5.8, -0.5, 2.4)

    # Uncompute
    ax.add_patch(FancyBboxPatch((6.2, -0.7), 1.0, 3.3, boxstyle="round,pad=0.08",
                 fc='#E0E0E0', ec='gray', lw=1, alpha=0.5))
    ax.text(6.7, 1.0, 'Un-\ncompute', fontsize=8, ha='center', va='center', color='gray')

    plt.tight_layout()
    plt.savefig('fig_circuit_overflow.pdf')
    plt.close()
    print("   -> fig_circuit_overflow.pdf saved.")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("IEEE TQE Publication Figure Generator")
    print("=" * 60)

    generate_fig1_before_after()
    generate_fig2_pareto()
    generate_fig3_measurement()
    generate_fig4_heavy_hex()
    generate_circuit_walkthrough_figs()

    print("\n" + "=" * 60)
    print("All figures generated successfully!")
    print("=" * 60)
    print("\nGenerated files (vector PDF):")
    print("  1. fig_before_after.pdf    (Figure 1: Traditional vs Proposed)")
    print("  2. fig_pareto.pdf          (Figure 2: Pareto Frontier)")
    print("  3. fig_measurement.pdf     (Figure 3: Measurement Histogram)")
    print("  4. fig_heavy_hex.pdf       (Figure 4: Heavy-Hex Mapping)")
    print("  5. fig_scaling.pdf is written by scripts/reproducibility/large_scale_resources.py --outputs (measured data)")
    print("  6. fig_circuit_state_prep.pdf  (State Preparation)")
    print("  7. fig_circuit_edge_check.pdf  (Edge Collision Checker)")
    print("  8. fig_circuit_adder.pdf       (controlled incrementer adder)")
    print("  9. fig_circuit_overflow.pdf    (MSB Overflow + Kickback)")
    print("\nNext: Compile tqe_weighted.tex with pdflatex (run twice for refs).")
