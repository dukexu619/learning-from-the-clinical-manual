#!/bin/bash
# Stage 1, tables: SUMMARY.md and summary.json.
#SBATCH -J bench-collect
#SBATCH -p rome
#SBATCH -c 16
#SBATCH -t 01:30:00
set -eo pipefail
source ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench_env.sh
cd $REPO/src
python bench_collect.py --tag full --nboot 1000
echo "=== SUMMARY: $BENCH_RESULTS/full/SUMMARY.md ==="
