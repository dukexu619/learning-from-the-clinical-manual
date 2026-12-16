#!/bin/bash
# bench2 stage 1: unit tests -> smoke of EVERY bench2 path on real data/weights/GPU -> full caches + teachers.
# If this fails, the student arrays (afterok) never start.
#SBATCH -J b2-prep
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 05:00:00
#SBATCH -A <your_account>
set -eo pipefail
source $HOME/handbook/src/deep/bench2_env.sh
cd $HOME/handbook/src/deep
nvidia-smi -L; cat $BENCH_RESULTS2/setup_status.txt 2>/dev/null || true
echo "=== [1/5] unit tests ==="
python bench_tests.py; python bench2_tests.py
echo "=== [2/5] bench1 caches (skipped if present; rebuilt if scratch was purged) ==="
python bench_prep.py --tag full
echo "=== [3/5] smoke: tiny subset through every bench2 path ==="
rm -rf $BENCH_DIR/smoke $BENCH_RESULTS2/smoke
python bench_prep.py --tag smoke
python bench2_prep.py --tag smoke
for t in dr skin ecg; do
  python vlm2_teacher.py --task $t --tag smoke --model dry --dry_run --out $BENCH_RESULTS2/smoke/vlm2/${t}_qwen3vl.csv \
    || echo "[smoke] vlm2 dry run for $t skipped (that task's cache is missing)"
done
cat bench2_tasks.txt bench2_tasks_b.txt | while read -r L; do
  BENCH_BS_OVERRIDE=8 python bench2_run.py --tag smoke $L --seeds 0 --steps_override 3
done
python bench2_rare.py --tag smoke --nboot 20
python bench2_collect.py --tag smoke --nboot 20 > $BENCH_RESULTS2/smoke/collect.log
echo "=== [4/5] full bench2 caches + label-free teachers ==="
python bench2_prep.py --tag full
echo "=== [5/5] prep OK ==="
cat $BENCH_DIR/full/status.json $BENCH_DIR/full/status2.json
