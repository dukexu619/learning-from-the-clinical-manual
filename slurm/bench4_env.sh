# Paths and environment of the matched comparisons. Uses the caches of the earlier stages.
source ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench3_env.sh
export BENCH4_OUT=$WORK/runs/bench4/full
export HF_HUB_CACHE=$HF_BIG PYTHONPATH=$REPO/src
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset BENCH_BS_OVERRIDE BENCH_PRED_BS
