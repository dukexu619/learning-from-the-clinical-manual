#!/bin/bash
# bench2 student runs: one array task = one line of $TASKFILE (all 5 seeds and budgets). Resumable.
#SBATCH -J b2-run
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 08:00:00
#SBATCH -A <your_account>
set -eo pipefail
source $HOME/handbook/src/deep/bench2_env.sh
cd $HOME/handbook/src/deep
TASKFILE=${TASKFILE:-bench2_tasks.txt}
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $TASKFILE)
echo "array task $SLURM_ARRAY_TASK_ID ($TASKFILE): $LINE"
python bench2_run.py --tag full $LINE
