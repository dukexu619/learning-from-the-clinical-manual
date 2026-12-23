#!/bin/bash
# Stage 2, downloads and the vLLM environment, on a node with internet access.
#SBATCH -J b2-setup
#SBATCH -p staging
#SBATCH -c 8
#SBATCH -t 08:00:00
bash ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench2_setup.sh
