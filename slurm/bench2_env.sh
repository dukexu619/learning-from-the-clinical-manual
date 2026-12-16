# bench2_env.sh - environment for the bench2 jobs (sourced). Builds on bench_env.sh (same caches, same PTB-XL/MESA).
source $HOME/handbook/src/deep/bench_env.sh
export BENCH_RESULTS2=$HOME/handbook/runs/bench2       # small results, logs, SUMMARY2.md (HOME, purge-safe)
export HF_BIG=/scratch-shared/$USER/hf                 # big downloads: APTOS, HAM10000 mirror, Qwen3-VL, MedGemma
export TORCH_HOME=$HOME/torch                          # ImageNet ResNet-18 / ConvNeXt-T weights (small)
export DR_PSEUDO=$HOME/handbook/src/deep/runs/dr/vlm72b_pseudo.csv      # the paper's headline teachers
export SKIN_PSEUDO=$HOME/handbook/src/deep/runs/skin/vlm72b_pseudo.csv
export QWEN3VL=Qwen/Qwen3-VL-32B-Instruct-FP8
export MEDGEMMA=google/medgemma-27b-it
export VLM2_ENV=/scratch-shared/$USER/conda_envs/vlm2          # big env -> scratch (HOME quota is full)
export CONDA_PKGS_DIRS=/scratch-shared/$USER/conda_pkgs PIP_CACHE_DIR=/scratch-shared/$USER/pip_cache
