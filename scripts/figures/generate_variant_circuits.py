"""
Block-level schematic of the full MSB-Overflow oracle for the three variants
(Min Width / Min Depth / Balanced).

The fully-decomposed circuit is hundreds of gate columns wide and unreadable,
so this draws each major stage as a labelled box (A_init, Offset, EdgeChk,
Add(w), Overflow CNOT, Uncompute, Diffuse). The only structural difference
between variants is how the per-edge validity ancillae are provisioned and
scheduled, which is exactly what these schematics make visible.

Example graph: a weighted 4-cycle, N=4 nodes, K=3 colors (q=2), edges
(0,1,1),(1,2,2),(2,3,3),(3,0,1) -> W_max=7 -> score width S=4.
Edge ancillae: Min Width=1, Min Depth=|E|=4, Balanced=C*=3.
"""
import math
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate

# ----- example instance -----
N, K = 4, 3
EDGES = [(0, 1, 1), (1, 2, 2), (2, 3, 3), (3, 0, 1)]
q = math.ceil(math.log2(K))          # 2 qubits per node
W_MAX = sum(w for _, _, w in EDGES)  # 7
S = math.ceil(math.log2(W_MAX + 1)) + 1   # 4
E = len(EDGES)

def cstar(E):
    return math.ceil((1 + math.sqrt(8 * E - 7)) / 2)

def box(qc, label, qubits):
    """Append a labelled block spanning `qubits`."""
    qc.append(Gate(label, len(qubits), []), qubits)

def build_schematic(variant):
    if variant == "Min Width":
        n_anc = 1
    elif variant == "Min Depth":
        n_anc = E
    else:  # Balanced
        n_anc = cstar(E)

    color = QuantumRegister(N * q, "color")
    anc = QuantumRegister(n_anc, "edge")
    score = QuantumRegister(S, "score")
    phase = QuantumRegister(1, "phase")
    qc = QuantumCircuit(color, anc, score, phase)

    def node_qubits(i):
        return [color[i * q + j] for j in range(q)]

    # 1. state preparation over valid colorings
    box(qc, "A_init", list(color))
    # phase ancilla into |->
    qc.x(phase[0]); qc.h(phase[0])
    qc.barrier()

    # 2. classical offset load
    box(qc, "Offset", list(score))
    qc.barrier()

    # 3. per-edge: collision check -> controlled add -> uncheck
    if variant == "Min Width":
        for idx, (u, v, w) in enumerate(EDGES):
            qedge = node_qubits(u) + node_qubits(v) + [anc[0]]
            box(qc, "EdgeChk", qedge)
            box(qc, f"Add({w})", [anc[0]] + list(score))
            box(qc, "EdgeChk†", qedge)
        qc.barrier()
    elif variant == "Min Depth":
        # all collision checks first (one independent ancilla per edge)
        for idx, (u, v, w) in enumerate(EDGES):
            box(qc, "EdgeChk", node_qubits(u) + node_qubits(v) + [anc[idx]])
        qc.barrier()
        for idx, (u, v, w) in enumerate(EDGES):
            box(qc, f"Add({w})", [anc[idx]] + list(score))
        qc.barrier()
        for idx, (u, v, w) in enumerate(EDGES):
            box(qc, "EdgeChk†", node_qubits(u) + node_qubits(v) + [anc[idx]])
        qc.barrier()
    else:  # Balanced: batches of C edges
        C = n_anc
        for b in range(0, E, C):
            batch = EDGES[b:b + C]
            for k, (u, v, w) in enumerate(batch):
                box(qc, "EdgeChk", node_qubits(u) + node_qubits(v) + [anc[k]])
            for k, (u, v, w) in enumerate(batch):
                box(qc, f"Add({w})", [anc[k]] + list(score))
            for k, (u, v, w) in enumerate(batch):
                box(qc, "EdgeChk†", node_qubits(u) + node_qubits(v) + [anc[k]])
            qc.barrier()

    # 4. MSB overflow -> phase kickback (single CNOT)
    qc.cx(score[S - 1], phase[0])
    qc.barrier()

    # 5. uncompute accumulation + offset (mirror of steps 2-3)
    box(qc, "Uncompute (edges + Offset)†", list(anc) + list(score))
    qc.barrier()

    # 6. diffusion about the valid subspace
    box(qc, "Diffuse", list(color))
    return qc

for variant, fname in [("Min Width", "fig_circuit_full_minwidth.pdf"),
                       ("Min Depth", "fig_circuit_full_mindepth.pdf"),
                       ("Balanced", "fig_circuit_full_balanced.pdf")]:
    qc = build_schematic(variant)
    fig = qc.draw("mpl", fold=-1, scale=0.7, style={"name": "bw"})
    fig.suptitle(f"Full MSB-Overflow Oracle --- {variant} variant "
                 f"(N={N}, K={K}, |E|={E})", fontsize=11)
    fig.savefig(fname, bbox_inches="tight")
    print(f"saved {fname}")
