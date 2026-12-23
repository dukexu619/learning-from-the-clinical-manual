#!/bin/bash
# Stage 3, download of the external cohorts, on a node with internet access.
#SBATCH -J b3-setup
#SBATCH -p staging
#SBATCH -c 8
#SBATCH -t 06:00:00
bash ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench3_setup.sh
