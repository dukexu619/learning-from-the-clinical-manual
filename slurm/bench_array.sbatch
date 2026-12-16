#!/bin/bash
# Stage 2: one array task = one line of bench_tasks.txt (task x arm x kind, all 5 seeds and budgets).
# Resumable: re-running a task skips configs already recorded.
#SBATCH -J bench-run
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 06:00:00
#SBATCH -A <your_account>
set -eo pipefail
source $HOME/handbook/src/deep/bench_env.sh
cd $HOME/handbook/src/deep
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" bench_tasks.txt)
echo "array task $SLURM_ARRAY_TASK_ID: $LINE"
python bench_run.py --tag full $LINE
