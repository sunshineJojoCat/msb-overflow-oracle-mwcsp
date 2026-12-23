# Research Resources

Self-contained reproducibility package for the paper

> **Advancing Quantum Graph Coloring: Custom State Preparation and MSB-Overflow Oracles for the Maximum Weight Colorable Subgraph Problem**
> W. Issariyawat and K. Suksen (Chulalongkorn University), 2026.

Every table and figure in the paper can be regenerated from a script in this
folder. The paper PDF itself is distributed separately through the journal;
this repository contains the reproducibility code, the published figures,
and the dependency lockfile.

---

## Public access

| Resource | Link |
|---|---|
| Source repository (live) | https://github.com/sunshineJojoCat/msb-overflow-oracle-mwcsp |
| Archived snapshot for the paper | Zenodo [DOI:10.5281/zenodo.20472159](https://doi.org/10.5281/zenodo.20472159) (release `v1.3`) |
| License | MIT (see `LICENSE`) |

## Citing the code

If you reuse any of these scripts, please cite the Zenodo snapshot in
addition to the paper:

```bibtex
@software{msb_overflow_oracle_2026,
  author    = {Issariyawat, Witchapat and Suksen, Kamonluk},
  title     = {{MSB-Overflow Oracle for MWCSP: Reproducibility Package}},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.3},
  doi       = {10.5281/zenodo.20472159},
  url       = {https://github.com/sunshineJojoCat/msb-overflow-oracle-mwcsp}
}
```

---

## Folder layout

```
msb-overflow-oracle-mwcsp/
├── README.md                              ← this file
├── LICENSE                                ← MIT
├── requirements.txt                       ← pinned Python dependencies
├── .gitignore
├── figures/                               ← 8 published vector PDFs (one per \includegraphics in the paper)
│   ├── fig_all_topologies.pdf
│   ├── fig_before_after.pdf
│   ├── fig_circuit_adder.pdf
│   ├── fig_circuit_edge_check.pdf
│   ├── fig_circuit_overflow.pdf
│   ├── fig_circuit_state_prep.pdf
│   ├── fig_measurement.pdf
│   └── fig_scaling.pdf
├── results/                               ← saved outputs of the long runs (JSON + run logs) that the table scripts read
│   ├── qaoa_comparison.json / .log
│   ├── large_scale_resources.json / .log
│   ├── noise_comparison.json, noise_comparison.log, noise_device.log
└── scripts/
    ├── reproduce_all.sh                   ← tests + every table from the saved results (--full: rerun the long runs too)
    ├── reproducibility/                   ← regenerates the paper's numerical claims
    │   ├── verify_table2.py               ← oracle constructors (Min Width, Min Depth, Balanced) + brute force
    │   ├── derived_numbers.py             ← tab:correctness (S, T, Offset, |S*|, R)
    │   ├── paper_ratios.py                ← tab:belletti_compare (with ../baselines/belletti_vs_state_prep.py)
    │   ├── variant_resources.py           ← tab:results_n
    │   ├── block_breakdown.py             ← tab:breakdown
    │   ├── ft_resources.py                ← exact Clifford+T counts used by the three scripts above
    │   ├── extend_table_scaling.py        ← tab:scaling_measured
    │   ├── frustrated_benchmarks.py       ← tab:frustrated
    │   ├── large_scale_resources.py       ← tab:scalability and fig_scaling.pdf
    │   ├── ft_estimate.py                 ← tab:ft_estimate
    │   ├── state_prep_alternatives.py     ← tab:state_prep
    │   ├── noise_comparison.py            ← tab:noisy
    │   └── noisy_simulation.py            ← noise model used by noise_comparison.py
    ├── figures/                           ← regenerates the published vector PDFs
    │   ├── generate_all_figures.py        ← 8 of 8 paper figures
    │   ├── generate_all_topologies.py     ← topology grid (Fig 2)
    │   ├── generate_publication_figures.py ← legacy variants
    │   └── export_pics.py                 ← misc image export helper
    └── baselines/                         ← baselines: QAOA (tab:empirical_scaling), Belletti, weighted ablation
        ├── weighted_ablation.py           ← tab:ablation
        ├── csp_savings.py                 ← tab:csp_savings
        ├── belletti_baseline.py           ← Belletti-style Boolean oracle
        ├── belletti_vs_state_prep.py      ← Belletti's code with A_init in place of Hadamards
        ├── qaoa_models.py                 ← one-hot QAOA, X and XY mixers (Qiskit + exact numpy)
        ├── qaoa_comparison.py             ← QAOA and Grover runs → results/qaoa_comparison.json
        ├── make_table7.py                 ← builds paper/tables/qaoa_comparison.tex
        ├── simulate_qaoa_paper_topologies.py
        ├── simulate_qaoa_mwcsp_full.py
        ├── simulate_qaoa_qiskit.py
        ├── qaoa_depth_sweep.py
        ├── test_full_qaoa_transpile.py
        └── test_liu_binary_qaoa.py
```

---

## Setup

Tested with Python 3.10.17. Create a fresh virtualenv and install from the
pinned dependency list:

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The pinned versions in `requirements.txt` are the exact ones used to
produce every numerical result in the paper (Qiskit 2.2.3, Qiskit-Aer
0.17.2, with NumPy / SciPy / NetworkX / Matplotlib / pandas / pypdf).

---

## Reproducing the paper's tables

Tables are listed by their LaTeX label (the Roman numbers depend on float placement).

| Label | Content | Script | Runtime |
|---|---|---|---|
| `tab:correctness` | Benchmarks: S, Target, Offset, \|S*\|, R | `scripts/reproducibility/derived_numbers.py` | seconds |
| `tab:results_n` | Qubits, depth, CNOTs, T-count, T-depth of the three variants; heavy-hex routing | `scripts/reproducibility/variant_resources.py --table` | ~26 s |
| `tab:scaling_measured` | Random graphs N=6..12, two seeds each | `scripts/reproducibility/extend_table_scaling.py` | ~5 min |
| `tab:breakdown` | Per-block depth / CNOTs / T-count of one Min Width iteration | `scripts/reproducibility/block_breakdown.py --table` | ~2 s |
| `tab:ablation` | Weighted baselines: initialization × comparator | `scripts/baselines/weighted_ablation.py --table` | ~18 s |
| `tab:noisy` | Every method under the same depolarizing noise model | `scripts/reproducibility/noise_comparison.py`, then `--table` | ~2.5 h, then seconds |
| `tab:empirical_scaling` | Grover vs XY- and X-mixer QAOA (success, gates, training, BBHT) | `scripts/baselines/qaoa_comparison.py`, then `scripts/baselines/make_table7.py` | ~90 min on 8 processes |
| `tab:belletti_compare` | Belletti, Unweighted CSP Oracle and Min Width per iteration | `scripts/reproducibility/paper_ratios.py`, `scripts/baselines/belletti_vs_state_prep.py` | minutes |
| `tab:csp_savings` | Belletti vs Unweighted CSP Oracle, one iteration block by block | `scripts/baselines/csp_savings.py --table` | ~2 s |
| `tab:frustrated` | Frustrated instances, exact noise-free success | `scripts/reproducibility/frustrated_benchmarks.py` | minutes |
| `tab:scalability` | Resources for N = 20, 50, 100 (also Fig. `fig_scaling.pdf`) | `scripts/reproducibility/large_scale_resources.py`, then `--outputs` | minutes, then seconds |
| `tab:ft_estimate` | Surface-code estimate (physical qubits, distance, run time) of complete runs | `scripts/reproducibility/ft_estimate.py --table` | ~2 s |
| `tab:state_prep` | Shukla–Vedula vs Qiskit `StatePreparation`, K ≤ 16 | `scripts/reproducibility/state_prep_alternatives.py --table` | ~1 s |

To rerun the tests and rebuild every table from the saved results in `results/`:

```bash
scripts/reproduce_all.sh          # tests + all tables and Fig. 8 (about 8 min)
scripts/reproduce_all.sh --full   # also reruns QAOA, the noise simulations and the large-graph counts (about 5 h: QAOA 96 min on 8 processes, noise 2.4 h + 1.3 h)
```

Tables are written to `paper/tables/` and Fig. 8 to `paper/fig_scaling.pdf`; the folder is created if it is missing.
Or run one script from its own folder, for example:

```bash
cd scripts/reproducibility
../../.venv/bin/python -u variant_resources.py --table
../../.venv/bin/python -u noise_comparison.py && ../../.venv/bin/python noise_comparison.py --table
```

The scripts import the oracle constructors from `verify_table2.py` and the
baselines from `scripts/baselines/`, so keep the folder layout as it is.

---

## Regenerating the figures

| Figure | Caption | Source |
|---|---|---|
| **1** (`fig:circuit_sp`) | Custom state preparation subcircuit (K=3, q=2) | `generate_all_figures.py` → `generate_circuit_walkthrough_figs()` |
| **2** (`fig:circuit_edge`) | Edge collision evaluation (q=2) | same |
| **3** (`fig:circuit_adder`) | Controlled incrementer adder for w=3 | same |
| **4** (`fig:circuit_overflow`) | MSB-Overflow detection + phase kickback | same |
| **5** (`fig:before_after`) | Traditional vs MSB-Overflow oracle vs recommended design | `generate_all_figures.py` → `generate_fig1_before_after()` |
| **6** (`fig:topologies`) | All five benchmark graphs (drawn from `benchmarks.py`) | `generate_all_topologies.py` |
| **7** (`fig:measurement`) | Exact outcome probabilities of Min Width on Frustrated K4 (weights from `benchmarks.py`) | `generate_all_figures.py` → `generate_fig3_measurement()` |
| **8** (`fig:scaling`) | Qubits and T-depth counted for N = 6..100 | `scripts/reproducibility/large_scale_resources.py --outputs` |

To regenerate every figure at once:

```bash
cd scripts/figures
../../../.venv/bin/python generate_all_figures.py
../../../.venv/bin/python generate_all_topologies.py
```

Vector PDFs land next to the script; copy them into `../../figures/` to overwrite the published versions. Figures are rendered at their true on-page width and exported as vector PDF so `\includegraphics` does not down-scale them, keeping all in-figure text at roughly the figure-caption font size.

---

## Oracle code (canonical source)

The three oracle variants — Min Width, Min Depth, Balanced — and the
state-preparation / adder / classical brute-force helpers live in
`scripts/reproducibility/verify_table2.py`. The same constructors are
imported by every table script, so any
algorithmic correction needs to be made in a single place.

Quick reference:

- `create_min_width_oracle(N, K, edges, target, grover_iters=1)`
- `create_min_depth_oracle(N, K, edges, target, grover_iters=1)`
- `create_balanced_oracle(N, K, edges, chunk_size, target, grover_iters=1)`
- `belletti_auto_chunk_size(E)` → optimal $C^*$ from §III
- `classical_best_score(N, K, edges)` → brute-force ground truth

The Min Width register layout is
`coloring(N·q) + edge_anc(1) + counter(S) + phase_anc(1)`,
giving the qubit-count formulas reported in §III and verified in Table II:

- $Q_{MW}\!=\!N\!\cdot\!q + S + 2$
- $Q_{MD}\!=\!N\!\cdot\!q + S + |E| + 1$
- $Q_{Bal}\!=\!N\!\cdot\!q + S + C + 1$

with $S = \lceil\log_2(W_{\max}+1)\rceil + 1$ (including the MSB overflow bit).

---

## Verification commit trail

The reproducibility scripts in this package back the following commits in
the main repository (most recent first):

- `5218260` — extend empirical scaling table to N=6..12 (adds Table VII)
- `19c0088` — trim flowery prose to a technical-neutral register
- `8c7c7d3` — add empirical noise sweep on IBM Heron-class depolarising model (adds Table VI)
- `89af451` — add Related Work on quantum arithmetic and threshold comparators
- `a425009` — add limitations subsection: Grover scaling + Target finding
- `15c249d` — fix Table II numbers and reconcile Q formulas with code

Each commit's diff is the diff that produced the corresponding paper section,
so running the scripts and comparing against the commit messages is a quick
sanity check.
