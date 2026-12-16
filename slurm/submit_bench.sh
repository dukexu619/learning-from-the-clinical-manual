#!/bin/bash
# submit_bench.sh - run on the Snellius LOGIN node. Checks/fetches prerequisites, then submits the chain
#   prep (smoke + full caches)  ->  18-task array (max 6 in parallel)  ->  collector
#   bash submit_bench.sh          full chain
#   bash submit_bench.sh resume   skip prep; re-submit the array (finished configs are skipped) + collector
set -eo pipefail
MODE=${1:-full}
source $HOME/handbook/src/deep/bench_env.sh
cd $HOME/handbook/src/deep
mkdir -p $BENCH_RESULTS/logs
for f in bench_common.py bench_prep.py bench_run.py bench_collect.py bench_tests.py bench_tasks.txt \
         physioomni_perceiver.py signal_findings.py manual_rules.py ecg_ptbxl.py; do
  [ -f "$f" ] || { echo "MISSING $f in $(pwd) - sync the code first"; exit 1; }
done
[ -d $HOME/PhysioOmni/model ] || git clone https://github.com/935963004/PhysioOmni $HOME/PhysioOmni
echo "[check] PhysioOmni weights -> $HF_HOME (login node is online)"
HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as s; print('  ', s('Weibang/PhysioOmni'))"
NPTB=$(ls $PTBXL/records500/*/*.hea 2>/dev/null | wc -l)
NMESA=$(ls $MESA/*.npz 2>/dev/null | wc -l)
echo "[check] PTB-XL records500: $NPTB (expect 21799) | MESA subjects: $NMESA (expect 270; 0 -> sleep skipped)"
[ "$NPTB" -gt 20000 ] || { echo "PTB-XL incomplete at $PTBXL - stop"; exit 1; }
python bench_tests.py > /dev/null && echo "[check] unit tests pass"
NT=$(grep -c . bench_tasks.txt)
if [ "$MODE" = "resume" ]; then
  DEP=""; echo "[resume] skipping prep"
else
  J1=$(sbatch --parsable -o $BENCH_RESULTS/logs/prep_%j.out bench_prep.sbatch); DEP="--dependency=afterok:$J1"
  echo "[submit] prep    $J1   (smoke of every path first; ~1h)"
fi
J2=$(sbatch --parsable $DEP --array=0-$((NT - 1))%6 -o $BENCH_RESULTS/logs/run_%A_%a.out bench_array.sbatch)
J3=$(sbatch --parsable --dependency=afterany:$J2 -o $BENCH_RESULTS/logs/collect_%j.out bench_collect.sbatch)
echo "[submit] array   $J2   ($NT tasks, <=6 GPUs at a time)"
echo "[submit] collect $J3"
echo
echo "Monitor:  squeue -u $USER      |  progress: tail -n 3 $BENCH_RESULTS/logs/run_${J2}_*.out"
echo "Result:   cat $BENCH_RESULTS/full/SUMMARY.md   (written by the collector when everything is done)"
