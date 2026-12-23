#!/bin/bash
# Submit stage 2 from a login node: downloads, caches, teachers, students, tables.
#   bash submit_bench2.sh              everything
#   bash submit_bench2.sh setup-here   run the downloads on the login node first
#   bash submit_bench2.sh resume       without downloads and caches; finished work is skipped
set -eo pipefail
MODE=${1:-full}
export REPO=$(cd "$(dirname "$0")/.." && pwd)
source $REPO/slurm/bench2_env.sh
cd $REPO/src
mkdir -p $BENCH_RESULTS2/logs
echo "[check] image teachers:"
for f in $DR_PSEUDO $SKIN_PSEUDO; do [ -s $f ] && echo "   ok  $f" || echo "   MISSING $f  (that image task will be skipped)"; done
NPTB=$(ls $PTBXL/records500/*/*.hea 2>/dev/null | wc -l); NMESA=$(ls $MESA/*.npz 2>/dev/null | wc -l)
echo "[check] PTB-XL records500: $NPTB | MESA nights: $NMESA"
[ -d $HOME/PhysioOmni/model ] || git clone https://github.com/935963004/PhysioOmni $HOME/PhysioOmni
HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as s; s('Weibang/PhysioOmni')" > /dev/null && echo "[check] PhysioOmni weights ok"
python bench2_tests.py > /dev/null && echo "[check] bench2 unit tests pass"
NA=$(grep -c . $REPO/slurm/bench2_tasks.txt); NB=$(grep -c . $REPO/slurm/bench2_tasks_b.txt)

if [ "$MODE" = "setup-here" ]; then bash $REPO/slurm/bench2_setup.sh; MODE=full; SETUP_DONE=1; fi
if [ "$MODE" = "resume" ]; then
  DEPP=""; DEPV=""; echo "[resume] skipping setup + prep"
else
  if [ -z "$SETUP_DONE" ]; then
    J0=$(sbatch --parsable -o $BENCH_RESULTS2/logs/setup_%j.out $REPO/slurm/bench2_setup.sbatch)
    echo "[submit] setup   $J0   (staging node: downloads ~100 GB + vlm2 env; ~1 h)"
    J1=$(sbatch --parsable --dependency=afterany:$J0 -o $BENCH_RESULTS2/logs/prep_%j.out $REPO/slurm/bench2_prep.sbatch)
  else
    J1=$(sbatch --parsable -o $BENCH_RESULTS2/logs/prep_%j.out $REPO/slurm/bench2_prep.sbatch)
  fi
  echo "[submit] prep    $J1   (tests + smoke of every path + caches; ~1-2 h)"
  DEPP="--dependency=afterok:$J1"; DEPV="--dependency=afterok:$J1"
fi
JA=$(sbatch --parsable $DEPP --array=0-$((NA - 1))%8 -o $BENCH_RESULTS2/logs/runA_%A_%a.out $REPO/slurm/bench2_array.sbatch)
JV=$(sbatch --parsable $DEPV -o $BENCH_RESULTS2/logs/vlm_%j.out $REPO/slurm/bench2_vlm.sbatch)
JB=$(sbatch --parsable --dependency=afterany:$JV --array=0-$((NB - 1)) --export=ALL,TASKFILE=bench2_tasks_b.txt \
     -o $BENCH_RESULTS2/logs/runB_%A_%a.out $REPO/slurm/bench2_array.sbatch)
JC=$(sbatch --parsable --dependency=afterany:$JA:$JB -o $BENCH_RESULTS2/logs/collect_%j.out $REPO/slurm/bench2_collect.sbatch)
echo "[submit] array A $JA   ($NA student tasks, <=8 GPUs at a time)"
echo "[submit] vlm     $JV   (Qwen3-VL-32B + MedGemma teachers)"
echo "[submit] array B $JB   ($NB students on the Qwen3-VL teacher)"
echo "[submit] collect $JC"
echo
echo "Monitor : squeue -u $USER          setup log: cat $BENCH_RESULTS2/setup_status.txt"
echo "Progress: tail -n 2 $BENCH_RESULTS2/logs/runA_${JA}_*.out"
echo "Result  : cat $BENCH_RESULTS2/full/SUMMARY2.md   (written by the collector at the end)"
