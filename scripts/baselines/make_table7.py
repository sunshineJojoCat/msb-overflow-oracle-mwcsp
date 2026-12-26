"""Build Table VII (tab:empirical_scaling) and the numbers quoted in Section IV-J from qaoa_comparison.json.

Writes paper/tables/qaoa_comparison.tex (or the path given as the second argument) and prints every number the
text quotes. journal-revision/checks/verify_phase1.py imports `facts` to check the text against the same values.
Run: .venv/bin/python scripts/baselines/make_table7.py [qaoa_comparison.json] [out.tex]
"""
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from benchmarks import TOPOLOGIES  # noqa: E402
from qaoa_models import Instance, OneHotSubspace  # noqa: E402

JSON = ROOT / "results" / "qaoa_comparison.json"
OUT = ROOT / "paper" / "tables" / "qaoa_comparison.tex"
K = 3


def n(x):
    return f"{round(x):,}".replace(",", "{,}")


def summarise(name, e):
    g, xy7 = e["grover"], e["xy"][-1]
    xyc = min(e["xy"], key=lambda r: r["gates"] / r["best_P"])
    best_lam = max(e["x"], key=lambda lam: e["x"][lam]["rows"][-1]["best_P"])
    x7 = e["x"][best_lam]["rows"][-1]
    return dict(
        name=name, N=e["N"], g=g, rec=e["grover_rec"], xy7=xy7, lam=float(best_lam), x7=x7,
        xy_per_success=xy7["gates"] / xy7["best_P"],
        xyc=xyc, xyc_per_success=xyc["gates"] / xyc["best_P"],
        xyc_train_gates=sum(r["evals"] * r["gates"] for r in e["xy"] if r["p"] <= xyc["p"]),
        x_per_success=x7["gates"] / x7["best_P"],
        xy_train_gates=sum(r["evals"] * r["gates"] for r in e["xy"]),
        guess=g["opt_count"] / K ** e["N"],
        guess_gates=g["g_init"] * K ** e["N"] / g["opt_count"],
        closed_form=math.sin((2 * g["R"] + 1) * math.asin(math.sqrt(g["opt_count"] / K ** e["N"]))) ** 2,
        x_all_lambda=[v["rows"][-1]["best_P"] for v in e["x"].values()],
        gs_optimal=all(v["ground_state_is_optimal"] for v in e["x"].values()),
        x_evals=sum(v["rows"][-1]["evals_cumulative"] for v in e["x"].values()),
    )


def spectrum(name, params):
    """Optima count, first excited level (count, gap) and the trained XY state's probability on that level."""
    _, N, _, E = next(t for t in TOPOLOGIES if t[0] == name)
    inst = Instance(N, E)
    sub = OneHotSubspace(inst)
    cost = inst.collision[sub.full_index]
    levels, counts = np.unique(cost, return_counts=True)
    prob = np.abs(sub.state(params)) ** 2
    return dict(n_opt=int(counts[0]), n_first=int(counts[1]), gap=float(levels[1] - levels[0]),
                p_opt=float(prob[cost == levels[0]].sum()), p_first=float(prob[cost == levels[1]].sum()))


def facts(data):
    rows = [summarise(name, e) for name, e in data.items()]
    xy_best = sorted(r["xy7"]["best_P"] for r in rows)
    worst = min(rows, key=lambda r: r["xy7"]["best_P"])
    xy_wins = [r for r in rows if r["xy_per_success"] < r["g"]["gates_per_success"]]
    g_wins = [r for r in rows if r not in xy_wins]
    return dict(
        rows=rows,
        grover_P=(min(r["g"]["P"] for r in rows), max(r["g"]["P"] for r in rows)),
        grover_gates=(min(r["g"]["gates"] for r in rows), max(r["g"]["gates"] for r in rows)),
        closed_form_dev=max(abs(r["g"]["P"] - r["closed_form"]) for r in rows),
        xy_best_top4=(xy_best[1], xy_best[-1]), xy_worst=(worst["name"], worst["xy7"]["best_P"]),
        xy_median=(min(r["xy7"]["median_P"] for r in rows), max(r["xy7"]["median_P"] for r in rows)),
        xy_gates=(min(r["xy7"]["gates"] for r in rows), max(r["xy7"]["gates"] for r in rows)),
        xy_evals=(min(r["xy7"]["evals_cumulative"] for r in rows), max(r["xy7"]["evals_cumulative"] for r in rows)),
        xy_cheaper=([r["name"] for r in xy_wins], min(r["g"]["gates_per_success"] / r["xy_per_success"] for r in xy_wins),
                    max(r["g"]["gates_per_success"] / r["xy_per_success"] for r in xy_wins)),
        grover_cheaper=([r["name"] for r in g_wins], [r["xy_per_success"] / r["g"]["gates_per_success"] for r in g_wins]),
        train_over_grover=(min(r["xy_train_gates"] / r["g"]["gates"] for r in rows),
                           max(r["xy_train_gates"] / r["g"]["gates"] for r in rows)),
        depth_ratio=(min(r["g"]["depth"] / r["xy7"]["depth"] for r in rows), max(r["g"]["depth"] / r["xy7"]["depth"] for r in rows)),
        grover_fewer_gates=sorted(r["name"] for r in rows if r["g"]["gates"] < r["xy7"]["gates"]),
        x_best=(min(r["x7"]["best_P"] for r in rows), max(r["x7"]["best_P"] for r in rows)),
        x_median_max=max(r["x7"]["median_P"] for r in rows),
        x_all_lambda=(min(p for r in rows for p in r["x_all_lambda"]), max(p for r in rows for p in r["x_all_lambda"])),
        x_gs_optimal=all(r["gs_optimal"] for r in rows),
        x_evals_over_xy=(min(r["x_evals"] / r["xy7"]["evals_cumulative"] for r in rows),
                         max(r["x_evals"] / r["xy7"]["evals_cumulative"] for r in rows)),
        x_below_xy=all(r["x7"]["best_P"] < r["xy7"]["best_P"] for r in rows),
        bbht_below_known=all(r["g"]["bbht_gates"] < r["g"]["gates_per_success"] for r in rows),
        bbht_over_known=(min(r["g"]["bbht_gates"] / r["g"]["gates_per_success"] for r in rows),
                         max(r["g"]["bbht_gates"] / r["g"]["gates_per_success"] for r in rows)),
        guess=(min(r["guess"] for r in rows), max(r["guess"] for r in rows)),
        guess_cheapest=all(r["guess_gates"] < min(r["g"]["gates_per_success"], r["g"]["bbht_gates"], r["xy_per_success"],
                                                  r["x_per_success"]) for r in rows),
        rec_same_P=max(abs(r["rec"]["P"] - r["g"]["P"]) for r in rows),
        rec_over_ours=(min(r["g"]["gates_per_success"] / r["rec"]["gates_per_success"] for r in rows),
                       max(r["g"]["gates_per_success"] / r["rec"]["gates_per_success"] for r in rows)),
        rec_xy_cheaper=([r["name"] for r in rows if r["xy_per_success"] < r["rec"]["gates_per_success"]],
                        min((r["rec"]["gates_per_success"] / r["xy_per_success"] for r in rows
                             if r["xy_per_success"] < r["rec"]["gates_per_success"]), default=None),
                        max((r["rec"]["gates_per_success"] / r["xy_per_success"] for r in rows
                             if r["xy_per_success"] < r["rec"]["gates_per_success"]), default=None)),
        rec_grover_cheaper=[(r["name"], r["xy_per_success"] / r["rec"]["gates_per_success"]) for r in rows
                            if r["rec"]["gates_per_success"] <= r["xy_per_success"]],
        rec_adders={r["name"]: r["rec"]["adder"] for r in rows},
        xyc_p=sorted({r["xyc"]["p"] for r in rows}),
        xyc_P=(min(r["xyc"]["best_P"] for r in rows), max(r["xyc"]["best_P"] for r in rows)),
        xyc_beats_both=all(r["xyc_per_success"] < min(r["g"]["gates_per_success"], r["rec"]["gates_per_success"]) for r in rows),
        xyc_over_ours=(min(r["g"]["gates_per_success"] / r["xyc_per_success"] for r in rows),
                       max(r["g"]["gates_per_success"] / r["xyc_per_success"] for r in rows)),
        xyc_over_rec=(min(r["rec"]["gates_per_success"] / r["xyc_per_success"] for r in rows),
                      max(r["rec"]["gates_per_success"] / r["xyc_per_success"] for r in rows)),
        xyc_train_over_grover=(min(r["xyc_train_gates"] / r["g"]["gates"] for r in rows),
                               max(r["xyc_train_gates"] / r["g"]["gates"] for r in rows)),
        worst_spectrum=spectrum(worst["name"], data[worst["name"]]["xy"][-1]["best_params"]),
    )


def table(rows):
    head = r"""\begin{table*}[!t]
\caption{Grover with the MSB-Overflow oracle (Min Width) against one-hot QAOA, noise-free and exact. $P$ is the probability that one measurement returns a weighted optimum, computed from the final statevector. Gates and Depth are for the transpiled circuit ($\{cx, id, rz, sx, x\}$, optimization level~3, no measurements); Gates$/P$ is the expected number of gates per optimal sample. Grover uses the optimal $R$ for a known $|\mathcal{S}^*|$ and the optimal threshold $T$. QAOA: best of $20$ L-BFGS-B starts per depth (lowest expected cost; one start warm-started from $p{-}1$), median over the same $20$ starts, and Evals the objective evaluations summed over all starts and $p = 1,\dots,7$. For the X mixer, $\lambda$ is the penalty in $\{5, 10, 15, 30\}$ with the highest best-start $P$. XY, cheapest $p$: the depth $p \le 7$ with the fewest XY-QAOA gates per optimal sample, chosen after the run (it needs the optimum, as Grover's $R$ needs $|\mathcal{S}^*|$). Recommended: Grover with the design of Section~\ref{sec:ablation} ($\mathcal{A}_\mathrm{init}$, ripple-carry comparator, the cheaper adder of Table~\ref{tab:adders}) at the same $R$, so with the same $P$. Grover needs no evaluations. Script: \texttt{make\_table7.py}.}
\label{tab:empirical_scaling}
\centering
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{l cccrrr crr crrrrr ccr ccr}
\toprule
& \multicolumn{6}{c}{\textbf{Grover, MSB-Overflow} (no training)} & \multicolumn{3}{c}{\textbf{Recommended}} & \multicolumn{6}{c}{\textbf{XY-mixer QAOA}, $p{=}7$} & \multicolumn{3}{c}{\textbf{X-mixer QAOA}, $p{=}7$} & \multicolumn{3}{c}{\textbf{XY, cheapest} $p$} \\
\cmidrule(lr){2-7} \cmidrule(lr){8-10} \cmidrule(lr){11-16} \cmidrule(lr){17-19} \cmidrule(lr){20-22}
\textbf{Graph} & Qubits & $R$ & $P$ & Gates & Depth & Gates$/P$ & Qubits & Gates & Gates$/P$ & Qubits & $P$ best\,/\,med. & Gates & Depth & Gates$/P$ & Evals & $\lambda$ & $P$ best\,/\,med. & Gates & $p$ & $P$ & Gates$/P$ \\
\midrule
"""
    body = ""
    for r in rows:
        g, xy7, x7 = r["g"], r["xy7"], r["x7"]
        body += (f"{r['name']} & {g['qubits']} & {g['R']} & {g['P']:.3f} & {n(g['gates'])} & {n(g['depth'])} & {n(g['gates_per_success'])} & "
                 f"{r['rec']['qubits']} & {n(r['rec']['gates'])} & {n(r['rec']['gates_per_success'])} & {K * r['N']} & {xy7['best_P']:.3f}\\,/\\,{xy7['median_P']:.3f} & {n(xy7['gates'])} & {n(xy7['depth'])} & "
                 f"{n(r['xy_per_success'])} & {n(xy7['evals_cumulative'])} & {r['lam']:g} & "
                 f"{x7['best_P']:.3f}\\,/\\,{x7['median_P']:.3f} & {n(x7['gates'])} & "
                 f"{r['xyc']['p']} & {r['xyc']['best_P']:.3f} & {n(r['xyc_per_success'])} \\\\\n")
    return head + body + "\\bottomrule\n\\end{tabular}%\n}\n\\end{table*}\n"


def main():
    src = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else JSON
    out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    f = facts(json.loads(src.read_text()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table(f["rows"]))
    print(f"wrote {out.name}")
    for k, v in f.items():
        if k != "rows":
            print(f"{k:<20} {v}")
    print(f"{'graph':<20}{'G g/P':>8}{'XY g/P':>8}{'BBHT':>8}{'guess g':>8}{'XY train gates (1 shot/eval)':>30}")
    for r in f["rows"]:
        print(f"{r['name'].replace('$', ''):<20}{r['g']['gates_per_success']:>8.0f}{r['xy_per_success']:>8.0f}"
              f"{r['g']['bbht_gates']:>8.0f}{r['guess_gates']:>8.0f}{r['xy_train_gates']:>30.3e}")


if __name__ == "__main__":
    main()
