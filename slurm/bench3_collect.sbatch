#!/bin/bash
# bench3 final stage (afterany): refresh bench2 tables (dermoscopy re-run), rhythm/rare probe, all bench3 tables.
#SBATCH -J b3-collect
#SBATCH -p rome
#SBATCH -c 16
#SBATCH -t 05:00:00
#SBATCH -A <your_account>
set -eo pipefail
source $HOME/handbook/src/deep/bench3_env.sh
cd $HOME/handbook/src/deep
python bench2_collect.py --tag full --nboot 1000 > /dev/null
python bench3_rare.py --tag full --nboot 1000
python bench3_collect.py --tag full --nboot 1000 > /dev/null
echo "=== $BENCH_RESULTS2/full/SUMMARY2.md (refreshed) and SUMMARY3.md ==="
