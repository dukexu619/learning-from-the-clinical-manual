#!/bin/bash
# Submit stage 1 from a login node: caches, students, tables.
#   bash submit_bench.sh          everything
#   bash submit_bench.sh resume   without the caches; finished configurations are skipped
set -eo pipefail
MODE=${1:-full}
export REPO=$(cd "$(dirname "$0")/.." && pwd)
source $REPO/slurm/bench_env.sh
cd $REPO/src
mkdir -p $BENCH_RESULTS/logs
[ -d $HOME/PhysioOmni/model ] || git clone https://github.com/935963004/PhysioOmni $HOME/PhysioOmni
echo "[check] PhysioOmni weights -> $HF_HOME (login node is online)"
HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as s; print('  ', s('Weibang/PhysioOmni'))"
NPTB=$(ls $PTBXL/records500/*/*.hea 2>/dev/null | wc -l)
NMESA=$(ls $MESA/*.npz 2>/dev/null | wc -l)
echo "[check] PTB-XL records500: $NPTB (expect 21799) | MESA subjects: $NMESA (expect 270; 0 -> sleep skipped)"
[ "$NPTB" -gt 20000 ] || { echo "PTB-XL incomplete at $PTBXL - stop"; exit 1; }
python bench_tests.py > /dev/null && echo "[check] unit tests pass"
NT=$(grep -c . $REPO/slurm/bench_tasks.txt)
if [ "$MODE" = "resume" ]; then
  DEP=""; echo "[resume] skipping prep"
else
  J1=$(sbatch --parsable -o $BENCH_RESULTS/logs/prep_%j.out $REPO/slurm/bench_prep.sbatch); DEP="--dependency=afterok:$J1"
  echo "[submit] prep    $J1   (smoke of every path first; ~1h)"
fi
J2=$(sbatch --parsable $DEP --array=0-$((NT - 1))%6 -o $BENCH_RESULTS/logs/run_%A_%a.out $REPO/slurm/bench_array.sbatch)
J3=$(sbatch --parsable --dependency=afterany:$J2 -o $BENCH_RESULTS/logs/collect_%j.out $REPO/slurm/bench_collect.sbatch)
echo "[submit] array   $J2   ($NT tasks, <=6 GPUs at a time)"
echo "[submit] collect $J3"
echo
echo "Monitor:  squeue -u $USER      |  progress: tail -n 3 $BENCH_RESULTS/logs/run_${J2}_*.out"
echo "Result:   cat $BENCH_RESULTS/full/SUMMARY.md   (written by the collector when everything is done)"
