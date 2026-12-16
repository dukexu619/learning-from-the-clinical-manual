#!/bin/bash
# bench2 new teachers (vlm2 env): Qwen3-VL-32B-FP8 on DR / dermoscopy / ECG-text; MedGemma-27B contrast on DR /
# dermoscopy if its weights were downloadable. Each step is independent and skipped if its CSV already exists.
#SBATCH -J b2-vlm
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 08:00:00
#SBATCH -A <your_account>
source $HOME/handbook/src/deep/bench2_env.sh
cd $HOME/handbook/src/deep
conda activate $VLM2_ENV || { echo "vlm2 env missing -> skip the new-teacher part (D)"; exit 0; }
export PYTHONPATH=$HOME/handbook/src/deep HF_HUB_CACHE=$HF_BIG HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
O=$BENCH_RESULTS2/full/vlm2; mkdir -p $O
nvidia-smi -L
step() {  # name task model px
  [ -s $O/$2_$1.csv ] && { echo "[skip] $O/$2_$1.csv exists"; return; }
  python vlm2_teacher.py --task $2 --model $3 --img_px $4 --tag full --out $O/$2_$1.csv \
    && echo "[ok] $2_$1" || echo "[FAILED] $2_$1 (other steps continue)"
}
step qwen3vl dr   $QWEN3VL 768
step qwen3vl skin $QWEN3VL 450
step qwen3vl ecg  $QWEN3VL 0
if ls $HF_BIG/models--google--medgemma-27b-it/snapshots/*/config.json > /dev/null 2>&1; then
  step medgemma dr   $MEDGEMMA 768
  step medgemma skin $MEDGEMMA 450
else
  echo "[skip] MedGemma weights not present (gated) -> contrast skipped"
fi
echo "=== vlm done ==="; ls -la $O
