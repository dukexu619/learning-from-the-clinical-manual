#!/bin/bash
# bench2_setup.sh - needs INTERNET (staging partition job, or the login node with: bash submit_bench2.sh setup-here).
# Downloads datasets/models into $HF_BIG, ImageNet weights into $TORCH_HOME, and builds the `vlm2` conda env (recent
# vLLM for Qwen3-VL / MedGemma). Idempotent: anything already present is skipped. Writes $BENCH_RESULTS2/setup_status.txt
set -o pipefail
source $HOME/handbook/src/deep/bench2_env.sh
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p $HF_BIG $TORCH_HOME $BENCH_RESULTS2
S=$BENCH_RESULTS2/setup_status.txt; : > $S
note() { echo "$1" | tee -a $S; }
curl -sI --max-time 20 https://huggingface.co > /dev/null && note "internet: ok" || { note "internet: NONE -> stop"; exit 1; }
if [ -z "$SETUP_ONLY_ENV" ]; then

python - <<'PY' && note "torchvision weights: ok" || note "torchvision weights: FAILED"
import torchvision.models as m
m.resnet18(weights="IMAGENET1K_V1"); m.convnext_tiny(weights="IMAGENET1K_V1")
PY
dl() {  # repo type patterns...
  python - "$@" <<'PY'
import sys, os
from huggingface_hub import snapshot_download
repo, typ, pats = sys.argv[1], sys.argv[2], sys.argv[3:]
p = snapshot_download(repo, repo_type=typ, allow_patterns=pats or None, cache_dir=os.environ["HF_BIG"], max_workers=8)
print("  ->", p)
PY
}
dl RohanAi/Aptos-blindness-detection dataset "train_images/*" "train.csv" && note "APTOS: ok" || note "APTOS: FAILED"
HAMN=$(ls /scratch-shared/$USER/ham10000/*/*.jpg $HOME/data/ham10000/*/*.jpg 2>/dev/null | wc -l)
if [ "$HAMN" -lt 10000 ]; then
  dl marmal88/skin_cancer dataset "data/*" "*.parquet" && note "HAM10000 (HF mirror): ok" || note "HAM10000: FAILED"
else note "HAM10000 (folder, $HAMN images): ok"; fi
dl $QWEN3VL model && note "Qwen3-VL-32B-FP8: ok" || note "Qwen3-VL-32B-FP8: FAILED"
dl $MEDGEMMA model && note "MedGemma-27B: ok" || note "MedGemma-27B: SKIPPED (gated: accept the licence on huggingface.co and run 'huggingface-cli login' on Snellius once)"
fi

mkdir -p $(dirname $VLM2_ENV) $CONDA_PKGS_DIRS $PIP_CACHE_DIR
if [ ! -x $VLM2_ENV/bin/python ] || ! $VLM2_ENV/bin/python -c "import vllm" 2>/dev/null; then
  rm -rf $VLM2_ENV
  conda create -y -q -p $VLM2_ENV python=3.11 > /dev/null && conda activate $VLM2_ENV && \
  pip install -q "vllm>=0.11.0" pandas pyarrow pillow scikit-learn huggingface_hub && \
  note "vlm2 env: created at $VLM2_ENV" || note "vlm2 env: FAILED"
else
  note "vlm2 env: exists ($VLM2_ENV)"
fi
conda activate $VLM2_ENV 2>/dev/null && python -c "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__)" | tee -a $S
echo "=== setup done ==="; cat $S
