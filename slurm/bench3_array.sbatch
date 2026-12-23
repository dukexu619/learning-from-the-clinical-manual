#!/bin/bash
# Stage 3, students: one array task per line of the task file. Finished configurations are skipped.
#SBATCH -J b3-run
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 10:00:00
set -eo pipefail
source ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench3_env.sh
cd $REPO/src
TASKFILE=$REPO/slurm/${TASKFILE:-bench3_tasks.txt}
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $TASKFILE)
echo "array task $SLURM_ARRAY_TASK_ID ($TASKFILE): $LINE"
eval "$LINE"
