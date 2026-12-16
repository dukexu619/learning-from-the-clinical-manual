#!/bin/bash
# Stage 1 of the benchmark chain: fail fast (unit tests + smoke of EVERY path on the real data/weights/GPU),
# then build the full caches + teachers. If anything here fails, the array (afterok) never starts.
#SBATCH -J bench-prep
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 03:00:00
#SBATCH -A <your_account>
set -eo pipefail
source $HOME/handbook/src/deep/bench_env.sh
cd $HOME/handbook/src/deep
nvidia-smi -L
echo "=== [1/4] unit tests ==="
python bench_tests.py
echo "=== [2/4] smoke prep (tiny subset, real data + real PhysioOmni weights) ==="
rm -rf $BENCH_DIR/smoke $BENCH_RESULTS/smoke
python bench_prep.py --tag smoke
echo "=== [3/4] smoke run: every task x arm x kind, 3 steps ==="
BENCH_BS_OVERRIDE=8 python bench_run.py --tag smoke --all --seeds 0 --steps_override 3
python bench_collect.py --tag smoke --nboot 20 > $BENCH_RESULTS/smoke/collect.log
echo "=== [4/4] full prep ==="
python bench_prep.py --tag full
echo "=== prep OK ==="
cat $BENCH_DIR/full/status.json
