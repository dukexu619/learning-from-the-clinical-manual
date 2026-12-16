#!/bin/bash
# submit_bench2.sh - run on the Snellius LOGIN node. Plan: docs/bench2_plan.md. Submits the whole bench2 chain:
#   setup (staging node: downloads + vlm2 env) ─┬─> prep (tests, smoke of every path, caches, teachers) ─> array A (22)
#                                               └──────────────> vlm (new teachers, after prep) ─> array B (4) ─┐
#   collect (rare probe + tables) after A and B  <─────────────────────────────────────────────────────────────┘
#   bash submit_bench2.sh              full chain
#   bash submit_bench2.sh setup-here   do the downloads/env HERE on the login node first (if the staging job fails)
#   bash submit_bench2.sh resume       skip setup+prep; re-submit vlm (finished teachers skipped), arrays, collect
#   bash submit_bench2.sh redo-skin    strict-parser re-run of the dermoscopy new teachers (+ 72B parser audit) + collect
#   bash submit_bench2.sh fix [IDX]    vlm2 env only (no downloads) + array-A lines IDX (default 5,6,7,9,21) + vlm + B
#                                      + collect. Finished configs are skipped automatically.
set -eo pipefail
MODE=${1:-full}
source $HOME/handbook/src/deep/bench2_env.sh
cd $HOME/handbook/src/deep
mkdir -p $BENCH_RESULTS2/logs
for f in bench_common.py bench_prep.py bench_tests.py bench2_prep.py bench2_run.py bench2_rare.py bench2_collect.py \
         bench2_tests.py vlm2_teacher.py ecg_v2.py sleep_hmm.py bench2_tasks.txt bench2_tasks_b.txt bench2_setup.sh \
         physioomni_perceiver.py signal_findings.py manual_rules.py ecg_ptbxl.py ecg_teacher.py dr_vlm_teacher.py \
         skin_vlm_teacher.py bench2_redo_skin.sbatch; do
  [ -f "$f" ] || { echo "MISSING $f in $(pwd) - sync the code first"; exit 1; }
done
echo "[check] headline image teachers:"
for f in $DR_PSEUDO $SKIN_PSEUDO; do [ -s $f ] && echo "   ok  $f" || echo "   MISSING $f  (that image task will be skipped)"; done
NPTB=$(ls $PTBXL/records500/*/*.hea 2>/dev/null | wc -l); NMESA=$(ls $MESA/*.npz 2>/dev/null | wc -l)
echo "[check] PTB-XL records500: $NPTB | MESA nights: $NMESA"
[ -d $HOME/PhysioOmni/model ] || git clone https://github.com/935963004/PhysioOmni $HOME/PhysioOmni
HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as s; s('Weibang/PhysioOmni')" > /dev/null && echo "[check] PhysioOmni weights ok"
python bench2_tests.py > /dev/null && echo "[check] bench2 unit tests pass"
NA=$(grep -c . bench2_tasks.txt); NB=$(grep -c . bench2_tasks_b.txt)

if [ "$MODE" = "redo-skin" ]; then
  JR=$(sbatch --parsable -o $BENCH_RESULTS2/logs/redo_%j.out bench2_redo_skin.sbatch)
  JB=$(sbatch --parsable --dependency=afterok:$JR --array=2,3 --export=ALL,TASKFILE=bench2_tasks_b.txt \
       -o $BENCH_RESULTS2/logs/runB_%A_%a.out bench2_array.sbatch)
  JC=$(sbatch --parsable --dependency=afterany:$JB -o $BENCH_RESULTS2/logs/collect_%j.out bench2_collect.sbatch)
  echo "[redo-skin] teachers $JR | skin students on Qwen3-VL (only if its labels changed) $JB | collect $JC"
  echo "Check: grep -A3 '^\[' $BENCH_RESULTS2/logs/redo_${JR}.out | tail -30"
  exit 0
fi
if [ "$MODE" = "fix" ]; then
  IDX=${2:-5,6,7,9,21}
  J0=$(sbatch --parsable --export=ALL,SETUP_ONLY_ENV=1 -o $BENCH_RESULTS2/logs/setup_%j.out bench2_setup.sbatch)
  JA=$(sbatch --parsable --array=$IDX -o $BENCH_RESULTS2/logs/runA_%A_%a.out bench2_array.sbatch)
  JV=$(sbatch --parsable --dependency=afterany:$J0 -o $BENCH_RESULTS2/logs/vlm_%j.out bench2_vlm.sbatch)
  JB=$(sbatch --parsable --dependency=afterany:$JV --array=0-$((NB - 1)) --export=ALL,TASKFILE=bench2_tasks_b.txt \
       -o $BENCH_RESULTS2/logs/runB_%A_%a.out bench2_array.sbatch)
  JC=$(sbatch --parsable --dependency=afterany:$JA:$JB -o $BENCH_RESULTS2/logs/collect_%j.out bench2_collect.sbatch)
  echo "[fix] env-setup $J0 | array A lines $IDX: $JA | vlm $JV | array B $JB | collect $JC"
  echo "Monitor: squeue -u $USER ; cat $BENCH_RESULTS2/setup_status.txt ; tail -n 2 $BENCH_RESULTS2/logs/runA_${JA}_*.out"
  exit 0
fi
if [ "$MODE" = "setup-here" ]; then bash bench2_setup.sh; MODE=full; SETUP_DONE=1; fi
if [ "$MODE" = "resume" ]; then
  DEPP=""; DEPV=""; echo "[resume] skipping setup + prep"
else
  if [ -z "$SETUP_DONE" ]; then
    J0=$(sbatch --parsable -o $BENCH_RESULTS2/logs/setup_%j.out bench2_setup.sbatch)
    echo "[submit] setup   $J0   (staging node: downloads ~100 GB + vlm2 env; ~1 h)"
    J1=$(sbatch --parsable --dependency=afterany:$J0 -o $BENCH_RESULTS2/logs/prep_%j.out bench2_prep.sbatch)
  else
    J1=$(sbatch --parsable -o $BENCH_RESULTS2/logs/prep_%j.out bench2_prep.sbatch)
  fi
  echo "[submit] prep    $J1   (tests + smoke of every path + caches; ~1-2 h)"
  DEPP="--dependency=afterok:$J1"; DEPV="--dependency=afterok:$J1"
fi
JA=$(sbatch --parsable $DEPP --array=0-$((NA - 1))%8 -o $BENCH_RESULTS2/logs/runA_%A_%a.out bench2_array.sbatch)
JV=$(sbatch --parsable $DEPV -o $BENCH_RESULTS2/logs/vlm_%j.out bench2_vlm.sbatch)
JB=$(sbatch --parsable --dependency=afterany:$JV --array=0-$((NB - 1)) --export=ALL,TASKFILE=bench2_tasks_b.txt \
     -o $BENCH_RESULTS2/logs/runB_%A_%a.out bench2_array.sbatch)
JC=$(sbatch --parsable --dependency=afterany:$JA:$JB -o $BENCH_RESULTS2/logs/collect_%j.out bench2_collect.sbatch)
echo "[submit] array A $JA   ($NA student tasks, <=8 GPUs at a time)"
echo "[submit] vlm     $JV   (Qwen3-VL-32B + MedGemma teachers)"
echo "[submit] array B $JB   ($NB students on the Qwen3-VL teacher)"
echo "[submit] collect $JC"
echo
echo "Monitor : squeue -u $USER          setup log: cat $BENCH_RESULTS2/setup_status.txt"
echo "Progress: tail -n 2 $BENCH_RESULTS2/logs/runA_${JA}_*.out"
echo "Result  : cat $BENCH_RESULTS2/full/SUMMARY2.md   (written by the collector at the end)"
