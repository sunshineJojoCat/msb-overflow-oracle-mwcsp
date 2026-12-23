"""Table VII: QAOA (XY mixer, main; X mixer with a lambda sweep, secondary) against the MSB-Overflow Grover oracle.

Protocol (same for every model, instance and depth p = 1..7):
  20 L-BFGS-B starts per p (maxiter 300): one warm start interpolated from the best p-1 angles, the rest uniform
  in [-pi, pi]. "Best" = the start with the lowest objective (what a user would pick); "median" over the 20 starts.
Metrics: probability of a weighted optimum, transpiled gates and depth per circuit, gates per successful shot (gates / P),
training cost (objective evaluations summed over all starts and all p), and for Grover the exact expected cost of
Boyer-Brassard-Hoyer-Tapp exponential search when the number of optima is unknown.
The objective uses np.sum (numpy's pairwise summation), not a BLAS dot product, so results do not depend on the
BLAS library (Apple Accelerate also raises spurious floating-point warnings in matmul).

Run: .venv/bin/python scripts/baselines/qaoa_comparison.py   (writes results/qaoa_comparison.json)
     .venv/bin/python scripts/baselines/qaoa_comparison.py --recommended   (adds the recommended Grover design to the JSON)
"""
import json
import math
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from qiskit import transpile
from scipy.optimize import minimize

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "reproducibility"))
from benchmarks import TOPOLOGIES  # noqa: E402
from qaoa_models import Instance, OneHotSubspace, circuit_x, circuit_xy, state_x  # noqa: E402

SEED = 2026
P_MAX, STARTS, MAXITER = 7, 20, 300
LAMBDAS = (5.0, 10.0, 15.0, 30.0)
BASIS = ["cx", "id", "rz", "sx", "x"]
OUT = HERE.parents[1] / "results" / "qaoa_comparison.json"
_cache = {}


def _model(idx, lam):
    key = (idx, lam)
    if key not in _cache:
        _, N, _, E = TOPOLOGIES[idx]
        inst = Instance(N, E)
        _cache[key] = (inst, OneHotSubspace(inst) if lam is None else inst.ising(lam))
    return _cache[key]


def _run_start(task):
    idx, lam, x0 = task
    inst, m = _model(idx, lam)
    if lam is None:
        def probs(x):
            return np.abs(m.state(x)) ** 2
        cost, opt, valid = inst.collision[m.full_index], m.optimal, np.ones(len(m.optimal), bool)
    else:
        def probs(x):
            return np.abs(state_x(inst, m, x)) ** 2
        cost, opt, valid = m, inst.optimal, inst.valid
    res = minimize(lambda x: float(np.sum(probs(x) * cost)), x0, method="L-BFGS-B", options={"maxiter": MAXITER})
    pr = probs(res.x)
    return res.x.tolist(), float(res.fun), int(res.nfev), float(pr[opt].sum()), float(pr[valid].sum())


def interpolate(x, p_new):
    p = len(x) // 2
    g, b = np.asarray(x[:p]), np.asarray(x[p:])
    t, t_new = np.linspace(0, 1, p), np.linspace(0, 1, p_new)
    return np.concatenate([np.interp(t_new, t, g), np.interp(t_new, t, b)])


def sweep(pool, idx, lam):
    rows, warm, evals = [], None, 0
    for p in range(1, P_MAX + 1):
        rng = np.random.default_rng([SEED, idx, 0 if lam is None else int(lam), p])
        starts = ([interpolate(warm, p)] if warm is not None else []) + \
                 [rng.uniform(-math.pi, math.pi, 2 * p) for _ in range(STARTS - (warm is not None))]
        out = list(pool.map(_run_start, [(idx, lam, s) for s in starts]))
        best = min(out, key=lambda r: r[1])
        warm = best[0]
        evals += sum(r[2] for r in out)
        rows.append(dict(p=p, best_P=best[3], median_P=float(np.median([r[3] for r in out])), best_valid=best[4],
                         best_params=best[0], evals=sum(r[2] for r in out), evals_cumulative=evals))
    return rows


def resources(qc):
    t = transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=SEED)
    return t.size(), t.depth()


def bbht(theta, space):
    """Exact expected (attempts, Grover iterations) of Boyer-Brassard-Hoyer-Tapp search, lambda = 6/5, m capped at
    sqrt(space). Round k draws j uniformly from {0..ceil(m_k)-1} and succeeds with probability q_k, the mean of
    sin^2((2j+1) theta); once m is capped every round is identical, so the remaining rounds sum geometrically."""
    reach, att, its, m, cap = 1.0, 0.0, 0.0, 1.0, math.sqrt(space)
    while True:
        n = math.ceil(m)
        q = sum(math.sin((2 * j + 1) * theta) ** 2 for j in range(n)) / n
        if m >= cap:
            return att + reach / q, its + reach * (n - 1) / 2 / q
        att, its, reach = att + reach, its + reach * (n - 1) / 2, reach * (1 - q)
        m = min(6 / 5 * m, cap)


def grover(idx, recommended=False):
    """Our Min Width oracle, or with recommended=True the design of Section V-E (weighted_ablation.recommended_oracle)."""
    from frustrated_benchmarks import optima
    from verify_table2 import create_min_width_oracle
    from weighted_ablation import ablation_oracle, p_optimal, recommended_oracle
    name, N, K, E = TOPOLOGIES[idx]
    T, opt_w, _ = optima(N, K, E)
    theta = math.asin(math.sqrt(len(opt_w) / K ** N))
    R = math.floor((math.pi / 4) * math.sqrt(K ** N / len(opt_w)))
    if recommended:
        adder = recommended_oracle(N, E, T, R)[1]
        build = lambda r: ablation_oracle(N, E, T, r, "ainit", "carry", adder)
    else:
        adder = None
        build = lambda r: create_min_width_oracle(N, K, E, T, r)

    def g(r):
        qc = build(r)
        qc.remove_final_measurements()
        return resources(qc)
    (g_init, _), (g_one, _), (g_R, depth) = g(0), g(1), g(R)
    P = p_optimal(build(R), N, set(opt_w))
    att, its = bbht(theta, K ** N)
    return dict(R=R, P=P, qubits=build(1).num_qubits, gates=g_R, depth=depth, gates_per_success=g_R / P,
                g_init=g_init, g_iter=g_one - g_init, opt_count=len(opt_w), adder=adder,
                bbht_attempts=att, bbht_iterations=its, bbht_gates=att * g_init + its * (g_one - g_init))


def main():
    global P_MAX, STARTS, LAMBDAS, OUT
    if "--recommended" in sys.argv:
        results = json.loads(OUT.read_text())
        for idx, (name, *_) in enumerate(TOPOLOGIES):
            results[name]["grover_rec"] = grover(idx, recommended=True)
            print(name, results[name]["grover_rec"], flush=True)
        OUT.write_text(json.dumps(results, indent=1))
        return
    smoke = "--smoke" in sys.argv
    if smoke:
        P_MAX, STARTS, LAMBDAS = 2, 3, (15.0,)
        OUT = OUT.with_name("qaoa_comparison_smoke.json")
    results = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for idx, (name, N, _, E) in enumerate(TOPOLOGIES[:1] if smoke else TOPOLOGIES):
            inst = Instance(N, E)
            entry = {"N": N, "E": len(E), "opt_score": inst.opt_score, "grover": grover(idx)}
            xy = sweep(pool, idx, None)
            for r in xy:
                r["gates"], r["depth"] = resources(circuit_xy(inst, r["best_params"]))
            entry["xy"] = xy
            entry["x"] = {}
            for lam in LAMBDAS:
                rows = sweep(pool, idx, lam)
                for r in rows:
                    r["gates"], r["depth"] = resources(circuit_x(inst, lam, r["best_params"]))
                energy = inst.ising(lam)
                gs = np.isclose(energy, energy.min())
                entry["x"][str(lam)] = dict(rows=rows, ground_state_is_optimal=bool(np.all(inst.optimal[gs])))
            results[name] = entry
            g, x7 = entry["grover"], xy[-1]
            print(f"{name.replace('$', ''):<18} Grover P={g['P']:.4f} gates={g['gates']} | XY p7 best={x7['best_P']:.4f} "
                  f"median={x7['median_P']:.4f} gates={x7['gates']} evals={x7['evals_cumulative']} | X p7 best by lambda "
                  + " ".join(f"{l}:{entry['x'][str(l)]['rows'][-1]['best_P']:.3f}" for l in LAMBDAS), flush=True)
    OUT.write_text(json.dumps(results, indent=1))
    print(f"wrote results/{OUT.name}")


if __name__ == "__main__":
    main()
