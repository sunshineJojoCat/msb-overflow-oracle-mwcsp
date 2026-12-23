"""QAOA models for the MWCSP baseline: one-hot encoding with (a) the transverse-field X mixer and a penalty
term (the paper's original baseline) and (b) the constraint-preserving XY ring mixer from a W-state start.

Each model has a Qiskit circuit (for gate counts) and an exact numpy simulator (for fast optimization);
`check_against_qiskit` proves the two give the same state.
"""
import math
import pathlib
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation, XXPlusYYGate
from qiskit.quantum_info import Statevector

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from simulate_qaoa_paper_topologies import build_ising  # noqa: E402

K = 3
W3 = np.zeros(2 ** K)
W3[[1, 2, 4]] = 1 / math.sqrt(3)
RING = ((0, 1), (1, 2), (2, 0))


class Instance:
    """Bit q of a basis index is qubit q = node * K + color (Qiskit little-endian order)."""

    def __init__(self, N, edges):
        self.N, self.edges, self.n = N, edges, N * K
        idx = np.arange(2 ** self.n)
        self.bits = ((idx[:, None] >> np.arange(self.n)) & 1).astype(np.int8)
        per_node = self.bits.reshape(-1, N, K)
        self.valid = np.all(per_node.sum(axis=2) == 1, axis=1)
        colors = per_node.argmax(axis=2)
        self.collision = sum(w * (colors[:, u] == colors[:, v]) for u, v, w in edges).astype(float)
        best = self.collision[self.valid].min()
        self.optimal = self.valid & (self.collision == best)
        self.opt_score = sum(w for *_, w in edges) - best
        z = 1 - 2 * self.bits
        self.zz_xy = sum(w / 4 * z[:, u * K + k] * z[:, v * K + k] for u, v, w in edges for k in range(K)).astype(float)

    def ising(self, lam):
        h, J = build_ising(self.N, K, self.edges, lam)
        z = 1 - 2 * self.bits
        return (sum(c * z[:, q] for q, c in h.items()) + sum(c * z[:, a] * z[:, b] for (a, b), c in J.items())).astype(float)


def _apply_1q(psi, U, q, n):
    psi = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
    return np.einsum("ab,ibj->iaj", U, psi).reshape(-1)


def _apply_2q(psi, U, q0, q1, n):
    """U acts on (q1, q0) with q0 the less significant bit of its 4x4 index."""
    hi, lo = max(q0, q1), min(q0, q1)
    t = psi.reshape(2 ** (n - hi - 1), 2, 2 ** (hi - lo - 1), 2, 2 ** lo)
    U4 = U.reshape(2, 2, 2, 2)
    if q0 == lo:
        return np.einsum("abcd,icjdk->iajbk", U4, t).reshape(-1)
    return np.einsum("abcd,idjck->ibjak", U4, t).reshape(-1)


def _xxyy(theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[1, 0, 0, 0], [0, c, -1j * s, 0], [0, -1j * s, c, 0], [0, 0, 0, 1]], dtype=complex)


def state_x(inst, energy, params):
    p = len(params) // 2
    n = inst.n
    psi = np.full(2 ** n, 2 ** (-n / 2), dtype=complex)
    for layer in range(p):
        g, b = params[layer], params[p + layer]
        psi = psi * np.exp(-1j * g * energy)
        rx = np.array([[math.cos(b), -1j * math.sin(b)], [-1j * math.sin(b), math.cos(b)]])
        for q in range(n):
            psi = _apply_1q(psi, rx, q, n)
    return psi


def state_xy(inst, params):
    p = len(params) // 2
    n = inst.n
    w = W3.astype(complex)
    psi = w
    for _ in range(inst.N - 1):
        psi = np.kron(w, psi)
    for layer in range(p):
        g, b = params[layer], params[p + layer]
        psi = psi * np.exp(-1j * g * inst.zz_xy)
        U = _xxyy(2 * b)
        for i in range(inst.N):
            for a, c in RING:
                psi = _apply_2q(psi, U, i * K + a, i * K + c, n)
    return psi


def circuit_x(inst, lam, params):
    p = len(params) // 2
    h, J = build_ising(inst.N, K, inst.edges, lam)
    qc = QuantumCircuit(inst.n)
    qc.h(range(inst.n))
    for layer in range(p):
        g, b = params[layer], params[p + layer]
        for q, c in h.items():
            qc.rz(2 * g * c, q)
        for (q1, q2), c in J.items():
            qc.cx(q1, q2)
            qc.rz(2 * g * c, q2)
            qc.cx(q1, q2)
        for q in range(inst.n):
            qc.rx(2 * b, q)
    return qc


def circuit_xy(inst, params):
    p = len(params) // 2
    qc = QuantumCircuit(inst.n)
    for i in range(inst.N):
        qc.append(StatePreparation(W3), [i * K, i * K + 1, i * K + 2])
    for layer in range(p):
        g, b = params[layer], params[p + layer]
        for u, v, w in inst.edges:
            for k in range(K):
                qc.rzz(g * w / 2, u * K + k, v * K + k)
        for i in range(inst.N):
            for a, c in RING:
                qc.append(XXPlusYYGate(2 * b), [i * K + a, i * K + c])
    return qc


def check_against_qiskit(inst, trials=3, seed=0):
    rng = np.random.default_rng(seed)
    worst = 1.0
    for p in (1, 2, 3):
        for _ in range(trials):
            x = rng.uniform(-math.pi, math.pi, 2 * p)
            lam = 15.0
            fx = abs(np.vdot(Statevector(circuit_x(inst, lam, x)).data, state_x(inst, inst.ising(lam), x))) ** 2
            fxy = abs(np.vdot(Statevector(circuit_xy(inst, x)).data, state_xy(inst, x))) ** 2
            worst = min(worst, fx, fxy)
    return worst


class OneHotSubspace:
    """The XY mixer keeps every node in its single-excitation subspace, so the XY-QAOA state lives in the
    3^N-dimensional span of valid one-hot colorings. Basis index = sum_i c_i 3^i for color tuple c."""

    def __init__(self, inst):
        self.inst = inst
        cols = np.array(np.meshgrid(*[range(K)] * inst.N, indexing="ij")).reshape(inst.N, -1).T[:, ::-1]
        self.full_index = (2 ** (np.arange(inst.N) * K + cols)).sum(axis=1)
        self.zz = inst.zz_xy[self.full_index]
        self.optimal = inst.optimal[self.full_index]

    def mixer(self, beta):
        U = np.eye(2 ** K, dtype=complex)
        for a, c in RING:
            U = _embed_2q(_xxyy(2 * beta), a, c) @ U
        return U[np.ix_([1, 2, 4], [1, 2, 4])]

    def state(self, params):
        p = len(params) // 2
        N = self.inst.N
        psi = np.full(K ** N, K ** (-N / 2), dtype=complex)
        for layer in range(p):
            psi = psi * np.exp(-1j * params[layer] * self.zz)
            M = self.mixer(params[p + layer])
            t = psi.reshape([K] * N)
            for axis in range(N):
                t = np.moveaxis(np.tensordot(M, t, axes=([1], [axis])), 0, axis)
            psi = t.reshape(-1)
        return psi

    def to_full(self, psi):
        full = np.zeros(2 ** self.inst.n, dtype=complex)
        full[self.full_index] = psi
        return full


def _embed_2q(U, q0, q1, n=K):
    """Full 2^n matrix of the 2-qubit gate U on qubits (q1, q0), q0 the less significant bit of U's index."""
    M = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for col in range(2 ** n):
        b0, b1 = (col >> q0) & 1, (col >> q1) & 1
        for out in range(4):
            amp = U[out, 2 * b1 + b0]
            if amp != 0:
                row = col & ~(1 << q0) & ~(1 << q1) | ((out & 1) << q0) | (((out >> 1) & 1) << q1)
                M[row, col] += amp
    return M
