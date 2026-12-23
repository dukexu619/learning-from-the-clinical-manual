#!/bin/bash
# Stage 2, less common diagnoses and all tables: SUMMARY2.md.
#SBATCH -J b2-collect
#SBATCH -p rome
#SBATCH -c 16
#SBATCH -t 04:00:00
set -eo pipefail
source ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench2_env.sh
cd $REPO/src
python bench2_rare.py --tag full --nboot 1000
python bench2_collect.py --tag full --nboot 1000 > /dev/null
echo "=== SUMMARY: $BENCH_RESULTS2/full/SUMMARY2.md ==="
