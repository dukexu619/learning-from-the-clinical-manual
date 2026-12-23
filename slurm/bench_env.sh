# Paths and environment of the first stage. Sourced by the job scripts; edit the paths here.
export REPO=${REPO:-$HOME/learning-from-the-clinical-manual}      # this repository
export WORK=${WORK:-$HOME/manual-benchmark}                       # results and small data
export SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-your_account}             # SLURM account used by sbatch
export BIG=${BIG:-/scratch-shared/$USER}                          # caches, model weights, large downloads
source ~/miniforge3/etc/profile.d/conda.sh
conda activate manual
export PYTHONPATH=$HOME/PhysioOmni:$REPO/src:$PYTHONPATH          # github.com/935963004/PhysioOmni
export HF_HOME=$HOME/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes have no internet access
export PTBXL=$HOME/data/ptbxl                                     # PTB-XL v1.0.3 with records500
export MESA=$WORK/data/raweeg_mesa                                # output of extract_raw_eeg.py
export BENCH_DIR=$BIG/bench BENCH_RESULTS=$WORK/runs/bench
export PYTHONWARNINGS=ignore
