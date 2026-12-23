#!/bin/bash
# Stage 1, students: one array task per line of bench_tasks.txt. Finished configurations are skipped.
#SBATCH -J bench-run
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 06:00:00
set -eo pipefail
source ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench_env.sh
cd $REPO/src
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $REPO/slurm/bench_tasks.txt)
echo "array task $SLURM_ARRAY_TASK_ID: $LINE"
python bench_run.py --tag full $LINE
