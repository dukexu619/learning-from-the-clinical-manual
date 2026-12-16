#!/bin/bash
# bench3 stage 1: unit tests -> smoke of EVERY bench3 path (tiny subsets, real data/weights/GPU) -> full caches.
#SBATCH -J b3-prep
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 06:00:00
#SBATCH -A <your_account>
set -eo pipefail
source $HOME/handbook/src/deep/bench3_env.sh
cd $HOME/handbook/src/deep
nvidia-smi -L; cat $BENCH_RESULTS2/setup3_status.txt 2>/dev/null || true
echo "=== [1/4] unit tests ==="
python bench_tests.py; python bench2_tests.py; python bench3_tests.py
echo "=== [2/4] smoke caches (bench1 + bench2 + bench3 paths on tiny subsets) ==="
rm -rf $BENCH_DIR/smoke $BENCH_RESULTS2/smoke
python bench_prep.py --tag smoke
python bench2_prep.py --tag smoke
python bench3_prep.py --tag smoke
for t in dr skin messidor idrid isic ecgimg; do
  python vlm2_teacher.py --task $t --tag smoke --model dry --dry_run --out $BENCH_RESULTS2/smoke/vlm2/${t}_qwen3vl.csv \
    || echo "[smoke] vlm2 dry run for $t skipped (cache missing)"
done
echo "=== [3/4] smoke runs ==="
cat bench3_tasks.txt bench3_tasks_b.txt | sed 's/--tag full/--tag smoke/' | while read -r L; do
  BENCH_BS_OVERRIDE=8 eval "$L --seeds 0 --steps_override 3" || { echo "[smoke FAILED] $L"; exit 1; }
done
python bench3_rare.py --tag smoke --nboot 20
python bench3_collect.py --tag smoke --nboot 20 > $BENCH_RESULTS2/smoke/collect3.log
echo "=== [4/4] full bench3 caches ==="
python bench3_prep.py --tag full
echo "=== prep3 OK ==="; cat $BENCH_DIR/full/status3.json
