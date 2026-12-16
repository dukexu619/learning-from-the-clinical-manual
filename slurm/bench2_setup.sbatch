#!/bin/bash
# bench2 stage 0: downloads + vlm2 env on a staging node (has internet). See bench2_setup.sh.
#SBATCH -J b2-setup
#SBATCH -p staging
#SBATCH -c 8
#SBATCH -t 08:00:00
#SBATCH -A <your_account>
bash $HOME/handbook/src/deep/bench2_setup.sh
