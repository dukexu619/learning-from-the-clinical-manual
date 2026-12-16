#!/bin/bash
# bench2 final stage (afterany): rare-condition probe + all tables -> $BENCH_RESULTS2/full/SUMMARY2.md
#SBATCH -J b2-collect
#SBATCH -p rome
#SBATCH -c 16
#SBATCH -t 04:00:00
#SBATCH -A <your_account>
set -eo pipefail
source $HOME/handbook/src/deep/bench2_env.sh
cd $HOME/handbook/src/deep
python bench2_rare.py --tag full --nboot 1000
python bench2_collect.py --tag full --nboot 1000 > /dev/null
echo "=== SUMMARY: $BENCH_RESULTS2/full/SUMMARY2.md ==="
