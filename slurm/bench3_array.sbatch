#!/bin/bash
# bench3 runs: one array task = one line of $TASKFILE (all seeds). Resumable.
#SBATCH -J b3-run
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 10:00:00
#SBATCH -A <your_account>
set -eo pipefail
source $HOME/handbook/src/deep/bench3_env.sh
cd $HOME/handbook/src/deep
TASKFILE=${TASKFILE:-bench3_tasks.txt}
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $TASKFILE)
echo "array task $SLURM_ARRAY_TASK_ID ($TASKFILE): $LINE"
eval "$LINE"
