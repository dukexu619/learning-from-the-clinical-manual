#!/bin/bash
# Stage 3, less common diagnoses and all tables: SUMMARY3.md.
#SBATCH -J b3-collect
#SBATCH -p rome
#SBATCH -c 16
#SBATCH -t 05:00:00
set -eo pipefail
source ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench3_env.sh
cd $REPO/src
python bench2_collect.py --tag full --nboot 1000 > /dev/null
python bench3_rare.py --tag full --nboot 1000
python bench3_collect.py --tag full --nboot 1000 > /dev/null
echo "=== $BENCH_RESULTS2/full/SUMMARY2.md (refreshed) and SUMMARY3.md ==="
