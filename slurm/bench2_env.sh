# Paths and environment of the second stage. Builds on bench_env.sh.
source ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench_env.sh
export BENCH_RESULTS2=$WORK/runs/bench2
export HF_BIG=$BIG/hf TORCH_HOME=$HOME/torch
export DR_PSEUDO=$WORK/runs/dr/vlm72b_pseudo.csv                  # output of image_teachers.sbatch
export SKIN_PSEUDO=$WORK/runs/skin/vlm72b_pseudo.csv
export QWEN3VL=Qwen/Qwen3-VL-32B-Instruct-FP8 MEDGEMMA=google/medgemma-27b-it
export VLM2_ENV=$BIG/conda_envs/vlm2                              # environment with a recent vLLM
export CONDA_PKGS_DIRS=$BIG/conda_pkgs PIP_CACHE_DIR=$BIG/pip_cache
