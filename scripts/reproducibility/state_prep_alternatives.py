"""State preparation for one node register: Shukla-Vedula (ours) against Qiskit's generic StatePreparation (tab:state_prep; R1-M5).

Target: (1/sqrt(K)) sum_{c<K} |c> on q = ceil(log2 K) qubits, for every K in 3..16 that is not a power of two (a power
of two is H^q, no two-qubit gate). Both circuits are transpiled with the paper's basis and seed (level 3) and must
produce the target exactly. Rotations = rz angles that are not multiples of pi/4 after the exact Clifford+T pipeline
(ft_resources.py). Lower bound: the target is entangled across the MSB | rest cut whenever K is not a power of two
(Schmidt rank 2), so at least one two-qubit gate is needed.

Run: .venv/bin/python scripts/reproducibility/state_prep_alternatives.py [--table]
"""
import math
import pathlib
import sys

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector

from ft_resources import ft_counts
from verify_table2 import BASIS_GATES, SEED, _create_superposition_subcircuit

TABLE = pathlib.Path(__file__).resolve().parents[2] / "paper" / "tables" / "state_prep.tex"
KS = [K for K in range(3, 17) if K & (K - 1)]


def target(K):
    q = math.ceil(math.log2(K))
    v = np.zeros(2 ** q)
    v[:K] = 1 / math.sqrt(K)
    return q, v


def schmidt_rank_msb(K):
    q, v = target(K)
    return int(np.linalg.matrix_rank(v.reshape(2, 2 ** (q - 1)), tol=1e-12))


def cost(qc, v):
    t = transpile(qc, basis_gates=BASIS_GATES, optimization_level=3, seed_transpiler=SEED)
    assert abs(abs(np.vdot(v, Statevector(t).data)) - 1) < 1e-10, "state not prepared exactly"
    return dict(cx=t.count_ops().get("cx", 0), depth=t.depth(), rotations=ft_counts(qc)["rotations"])


def rows():
    out = []
    for K in KS:
        q, v = target(K)
        generic = QuantumCircuit(q)
        generic.append(StatePreparation(v), range(q))
        out.append(dict(K=K, q=q, rank=schmidt_rank_msb(K), sv=cost(_create_superposition_subcircuit(K, q), v),
                        generic=cost(generic, v)))
    return out


def facts(rs):
    return dict(
        all_entangled=all(r["rank"] == 2 for r in rs),
        sv_cx_range=(min(r["sv"]["cx"] for r in rs), max(r["sv"]["cx"] for r in rs)),
        generic_cx_range=(min(r["generic"]["cx"] for r in rs), max(r["generic"]["cx"] for r in rs)),
        sv_at_lower_bound=[r["K"] for r in rs if r["sv"]["cx"] == 1],
        sv_never_more_cx=all(r["sv"]["cx"] <= r["generic"]["cx"] for r in rs),
        sv_fewer_cx=[r["K"] for r in rs if r["sv"]["cx"] < r["generic"]["cx"]],
        sv_never_more_rotations=all(r["sv"]["rotations"] <= r["generic"]["rotations"] for r in rs),
        k3=next(r for r in rs if r["K"] == 3),
    )


def table(rs):
    lines = [r"""\begin{table}[!t]
\caption{Preparing $\frac{1}{\sqrt{K}}\sum_{c<K}|c\rangle$ on one node register of $q = \lceil \log_2 K \rceil$ qubits: the Shukla--Vedula construction used here (Algorithm~\ref{alg:ainit}) against Qiskit's generic \texttt{StatePreparation}, both transpiled as in Table~\ref{tab:results_n} and both exact. Rotations: non-Clifford$+T$ angles left after the exact decomposition of Section~\ref{sec:ft_resources}. For every $K$ shown the target is entangled, so at least one CNOT is needed. Script: \texttt{state\_prep\_alternatives.py}.}
\label{tab:state_prep}
\centering
\setlength{\tabcolsep}{5pt}
\begin{tabular}{rr rrr rrr}
\toprule
& & \multicolumn{3}{c}{Shukla--Vedula} & \multicolumn{3}{c}{\texttt{StatePreparation}} \\
\cmidrule(lr){3-5} \cmidrule(lr){6-8}
$K$ & $q$ & CNOTs & Depth & Rot. & CNOTs & Depth & Rot. \\
\midrule"""]
    for r in rs:
        a, b = r["sv"], r["generic"]
        lines.append(f"{r['K']} & {r['q']} & {a['cx']} & {a['depth']} & {a['rotations']} & {b['cx']} & {b['depth']} & {b['rotations']} \\\\")
    lines.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    return "\n".join(lines)


def main():
    rs = rows()
    print(f"{'K':>3}{'q':>3}{'rank':>5} | SV cx depth rot | generic cx depth rot")
    for r in rs:
        a, b = r["sv"], r["generic"]
        print(f"{r['K']:>3}{r['q']:>3}{r['rank']:>5} | {a['cx']:>5}{a['depth']:>6}{a['rotations']:>4} | {b['cx']:>10}{b['depth']:>6}{b['rotations']:>4}")
    for k, v in facts(rs).items():
        print(f"{k}: {v}")
    if "--table" in sys.argv:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_text(table(rs))
        print(f"wrote paper/tables/{TABLE.name}")


if __name__ == "__main__":
    main()
