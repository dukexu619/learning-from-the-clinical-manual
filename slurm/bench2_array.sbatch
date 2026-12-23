#!/bin/bash
# Stage 2, students: one array task per line of the task file. Finished configurations are skipped.
#SBATCH -J b2-run
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 08:00:00
set -eo pipefail
source ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench2_env.sh
cd $REPO/src
TASKFILE=$REPO/slurm/${TASKFILE:-bench2_tasks.txt}
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $TASKFILE)
echo "array task $SLURM_ARRAY_TASK_ID ($TASKFILE): $LINE"
python bench2_run.py --tag full $LINE
