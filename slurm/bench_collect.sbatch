#!/bin/bash
# Stage 3: aggregate everything (runs even if some array tasks failed: afterany) -> SUMMARY.md
#SBATCH -J bench-collect
#SBATCH -p rome
#SBATCH -c 16
#SBATCH -t 01:30:00
#SBATCH -A <your_account>
set -eo pipefail
source $HOME/handbook/src/deep/bench_env.sh
cd $HOME/handbook/src/deep
python bench_collect.py --tag full --nboot 1000
echo "=== SUMMARY: $BENCH_RESULTS/full/SUMMARY.md ==="
