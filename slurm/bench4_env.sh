# Snellius paths mirror bench_env.sh and bench2_env.sh. No setup or downloads.
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate handbook
export BENCH_DIR="/scratch-shared/$USER/bench" BENCH_RESULTS="$HOME/handbook/runs/bench"
export BENCH_RESULTS2="$HOME/handbook/runs/bench2" BENCH4_OUT="$HOME/handbook/runs/bench4/full"
export PTBXL="$HOME/data/ptbxl" ISIC_DIR="/scratch-shared/$USER/ext/isic2019"
export HF_BIG="/scratch-shared/$USER/hf" TORCH_HOME="$HOME/torch"
export HF_HUB_CACHE="$HF_BIG" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLM2_ENV="/scratch-shared/$USER/conda_envs/vlm2"
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset BENCH_BS_OVERRIDE BENCH_PRED_BS
