#!/bin/bash
# one-off: repair rare/rhythm gold labels (presence, not likelihood>0), then re-run the CPU-only analyses + tables
#SBATCH -J b3-fix
#SBATCH -p rome
#SBATCH -c 16
#SBATCH -t 05:00:00
#SBATCH -A <your_account>
set -eo pipefail
source $HOME/handbook/src/deep/bench3_env.sh
cd $HOME/handbook/src/deep
python fix_gold_presence.py
python bench2_rare.py --tag full --nboot 1000
python bench2_collect.py --tag full --nboot 1000 > /dev/null
python bench3_rare.py --tag full --nboot 1000
python bench3_collect.py --tag full --nboot 1000 > /dev/null
echo "=== refreshed SUMMARY2.md / SUMMARY3.md ==="
