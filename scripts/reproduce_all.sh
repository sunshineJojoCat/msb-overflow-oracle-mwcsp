#!/usr/bin/env bash
# Rerun the tests and regenerate every table, the scaling figure and the derived numbers of the paper.
#
# Usage: scripts/reproduce_all.sh          tests + every generator that runs in minutes (tables from saved results/*.json)
#        scripts/reproduce_all.sh --full   also reruns the long simulations that write results/*.json first:
#                                          QAOA (~90 min on 8 processes), noise (~2.5 h + ~1.3 h), large graphs (minutes),
#                                          break-even circuits (minutes)
# Tables are written to paper/tables/ and the figure to paper/fig_scaling.pdf (created if missing).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
run() { echo "== $*"; (cd "$ROOT/scripts/$1" && shift && "$PY" -u "$@"); }

for t in "$ROOT"/scripts/tests/test_*.py; do run tests "$(basename "$t")"; done

if [ "${1:-}" = "--full" ]; then
  run baselines qaoa_comparison.py
  run reproducibility noise_comparison.py
  run reproducibility noise_comparison.py --device
  run reproducibility large_scale_resources.py
  run reproducibility break_even.py
fi

run reproducibility derived_numbers.py
run reproducibility paper_ratios.py
run reproducibility variant_resources.py --table
run reproducibility block_breakdown.py --table
run reproducibility state_prep_alternatives.py --table
run reproducibility frustrated_benchmarks.py
run reproducibility extend_table_scaling.py
run reproducibility large_scale_resources.py --outputs
run reproducibility ft_estimate.py --table
run reproducibility break_even.py --table
run reproducibility noise_comparison.py --table
run baselines weighted_ablation.py --table
run baselines csp_savings.py --table
run baselines belletti_vs_state_prep.py
run baselines make_table7.py
echo "done: tables in paper/tables/, figure in paper/fig_scaling.pdf"
