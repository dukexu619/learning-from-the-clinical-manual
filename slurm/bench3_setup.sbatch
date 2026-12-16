#!/bin/bash
#SBATCH -J b3-setup
#SBATCH -p staging
#SBATCH -c 8
#SBATCH -t 06:00:00
#SBATCH -A <your_account>
bash $HOME/handbook/src/deep/bench3_setup.sh
