#!/bin/bash
# Submit stage 3 from a login node: downloads, caches, teachers, students, tables.
#   bash submit_bench3.sh          everything
#   bash submit_bench3.sh resume   without downloads and caches; finished work is skipped
set -eo pipefail
MODE=${1:-full}
export REPO=$(cd "$(dirname "$0")/.." && pwd)
source $REPO/slurm/bench3_env.sh
cd $REPO/src
mkdir -p $BENCH_RESULTS2/logs
NMM=$(ls $MESA_MM/*.npz 2>/dev/null | wc -l)
echo "[check] MESA multichannel nights: $NMM (expect 270; 0 -> the sleep intervention part is skipped)"
[ -x $VLM2_ENV/bin/python ] && echo "[check] vlm2 env ok ($VLM2_ENV)" || echo "[check] vlm2 env MISSING -> new-teacher steps will fail; run: bash slurm/bench2_setup.sh"
python bench3_tests.py > /dev/null && echo "[check] bench3 unit tests pass"
NA=$(grep -c . $REPO/slurm/bench3_tasks.txt); NB=$(grep -c . $REPO/slurm/bench3_tasks_b.txt)
if [ "$MODE" = "resume" ]; then
  DEPA=""; DEPV=""; echo "[resume] skipping setup3 + prep3"
else
  J0=$(sbatch --parsable -o $BENCH_RESULTS2/logs/setup3_%j.out $REPO/slurm/bench3_setup.sbatch)
  J1=$(sbatch --parsable --dependency=afterany:$J0 -o $BENCH_RESULTS2/logs/prep3_%j.out $REPO/slurm/bench3_prep.sbatch)
  echo "[submit] setup3  $J0   (downloads ~12 GB of external cohorts)"
  echo "[submit] prep3   $J1   (tests + smoke + caches)"
  DEPA="--dependency=afterok:$J1"; DEPV="--dependency=afterok:$J1"
fi
JA=$(sbatch --parsable $DEPA --array=0-$((NA - 1)) -o $BENCH_RESULTS2/logs/run3A_%A_%a.out $REPO/slurm/bench3_array.sbatch)
JV=$(sbatch --parsable $DEPV --export=ALL,TAG=full -o $BENCH_RESULTS2/logs/vlm3_%j.out $REPO/slurm/bench3_vlm.sbatch)
JB=$(sbatch --parsable --dependency=afterany:$JV --array=0-$((NB - 1)) --export=ALL,TASKFILE=bench3_tasks_b.txt \
     -o $BENCH_RESULTS2/logs/run3B_%A_%a.out $REPO/slurm/bench3_array.sbatch)
JC=$(sbatch --parsable --dependency=afterany:$JA:$JB -o $BENCH_RESULTS2/logs/collect3_%j.out $REPO/slurm/bench3_collect.sbatch)
echo "[submit] array A $JA ($NA tasks) | vlm3 $JV | array B $JB ($NB tasks) | collect3 $JC"
echo
echo "Monitor : squeue -u $USER ;  cat $BENCH_RESULTS2/setup3_status.txt"
echo "Result  : cat $BENCH_RESULTS2/full/SUMMARY3.md   (and the refreshed SUMMARY2.md)"
