#!/bin/bash
# submit_bench3.sh - run on the Snellius LOGIN node. Plan: docs/bench3_plan.md. Chain:
#   setup3 (staging: Chapman/Ningbo, ISIC-2019, Messidor-2, IDRiD) -> prep3 (tests + smoke of every path + caches)
#     -> array A: ECG external (PTB-XL -> Chapman/MIMIC), sleep multichannel students           (5 tasks)
#     -> vlm3: dermoscopy re-run (strict parser) + Qwen3-VL/MedGemma on external cohorts + ECG images
#          -> array B: DR/skin external + adaptation, skin students on the re-run teacher        (4 tasks)
#   collect3 (after A and B): refreshed SUMMARY2.md + SUMMARY3.md
#   bash submit_bench3.sh            full chain
#   bash submit_bench3.sh resume     skip setup + prep; re-submit vlm3 (finished steps skipped), arrays, collect
set -eo pipefail
MODE=${1:-full}
source $HOME/handbook/src/deep/bench3_env.sh
cd $HOME/handbook/src/deep
mkdir -p $BENCH_RESULTS2/logs
for f in bench3_prep.py bench3_ext.py bench3_rare.py bench3_collect.py bench3_tests.py ecg_v2.py sleep_mm.py sleep_hmm.py \
         vlm2_teacher.py bench2_run.py bench2_rare.py bench2_collect.py bench_common.py bench3_tasks.txt bench3_tasks_b.txt \
         bench3_setup.sh mimic_ecg.py; do
  [ -f "$f" ] || { echo "MISSING $f in $(pwd) - sync the code first"; exit 1; }
done
NMM=$(ls $MESA_MM/*.npz 2>/dev/null | wc -l)
echo "[check] MESA multichannel nights: $NMM (expect 270; 0 -> the sleep intervention part is skipped)"
[ -x $VLM2_ENV/bin/python ] && echo "[check] vlm2 env ok ($VLM2_ENV)" || echo "[check] vlm2 env MISSING -> new-teacher steps will fail; run: bash submit_bench2.sh fix 0"
python bench3_tests.py > /dev/null && echo "[check] bench3 unit tests pass"
NA=$(grep -c . bench3_tasks.txt); NB=$(grep -c . bench3_tasks_b.txt)
if [ "$MODE" = "resume" ]; then
  DEPA=""; DEPV=""; echo "[resume] skipping setup3 + prep3"
else
  J0=$(sbatch --parsable -o $BENCH_RESULTS2/logs/setup3_%j.out bench3_setup.sbatch)
  J1=$(sbatch --parsable --dependency=afterany:$J0 -o $BENCH_RESULTS2/logs/prep3_%j.out bench3_prep.sbatch)
  echo "[submit] setup3  $J0   (downloads ~12 GB of external cohorts)"
  echo "[submit] prep3   $J1   (tests + smoke + caches)"
  DEPA="--dependency=afterok:$J1"; DEPV="--dependency=afterok:$J1"
fi
JA=$(sbatch --parsable $DEPA --array=0-$((NA - 1)) -o $BENCH_RESULTS2/logs/run3A_%A_%a.out bench3_array.sbatch)
JV=$(sbatch --parsable $DEPV --export=ALL,TAG=full -o $BENCH_RESULTS2/logs/vlm3_%j.out bench3_vlm.sbatch)
JB=$(sbatch --parsable --dependency=afterany:$JV --array=0-$((NB - 1)) --export=ALL,TASKFILE=bench3_tasks_b.txt \
     -o $BENCH_RESULTS2/logs/run3B_%A_%a.out bench3_array.sbatch)
JC=$(sbatch --parsable --dependency=afterany:$JA:$JB -o $BENCH_RESULTS2/logs/collect3_%j.out bench3_collect.sbatch)
echo "[submit] array A $JA ($NA tasks) | vlm3 $JV | array B $JB ($NB tasks) | collect3 $JC"
echo
echo "Monitor : squeue -u $USER ;  cat $BENCH_RESULTS2/setup3_status.txt"
echo "Result  : cat $BENCH_RESULTS2/full/SUMMARY3.md   (and the refreshed SUMMARY2.md)"
