#!/bin/bash
# Submit the text tasks from a login node. Missing files are downloaded.
#   bash submit_bench5.sh check   fetch missing files, run tests and checks; no job
#   bash submit_bench5.sh all     the same, then submit one GPU job
set -eo pipefail
export REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO/src"
source "$REPO/slurm/bench5_env.sh"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
mode=${1:-check}
[[ $mode == check || $mode == all ]] || { echo "Use check or all" >&2; exit 2; }
mkdir -p "$BENCH5_OUT" "$BENCH5_OUT/../logs" "$TEXT_DATA"

get() {  # file url
  [[ -s $TEXT_DATA/$1 ]] && return
  echo "[setup] $1"
  curl -fsSL --retry 3 -o "$TEXT_DATA/$1.part" "$2" && mv "$TEXT_DATA/$1.part" "$TEXT_DATA/$1"
}
hf=https://huggingface.co/datasets/pietrolesci/pubmed-200k-rct/resolve/main/data
gh=https://raw.githubusercontent.com/sebischair/Medical-Abstracts-TC-Corpus/main
get pubmed200k_train.parquet $hf/train-00000-of-00001-12ed98a863dcf4b2.parquet
get pubmed200k_test.parquet $hf/test-00000-of-00001-1d0cf0c8a9ba23df.parquet
get medical_tc_train.csv $gh/medical_tc_train.csv
get medical_tc_test.csv $gh/medical_tc_test.csv
echo "[setup] model files (downloads only what is missing)"
python - <<'PY'
import os
from huggingface_hub import snapshot_download as get
for repo, pat in ((os.environ["TEXT_STUDENT"], ["*.json", "*.txt", "*.safetensors"]), (os.environ["TEXT_TEACHER"], None)):
    print("  ", get(repo, allow_patterns=pat))
PY
if python -c 'import vllm' 2>/dev/null; then echo "[check] vLLM: main environment"
elif [[ -x $VLM2_ENV/bin/python ]] && "$VLM2_ENV/bin/python" -c 'import vllm, pandas, pyarrow' 2>/dev/null; then
  echo "[check] vLLM: $VLM2_ENV"
else echo "[check] no environment with vLLM, pandas and pyarrow" >&2; exit 1; fi
python -c 'import torch, transformers, pyarrow, sklearn'
python bench5_tests.py
python bench5_text.py check
[[ $mode == check ]] && { echo "Checks passed. No job submitted."; exit 0; }
if squeue -h -u "$USER" -o '%j' | grep -qx b5-text; then echo "b5-text is already queued or running."; exit 0; fi
id=$(sbatch --parsable -J b5-text --chdir="$PWD" -o "$BENCH5_OUT/../logs/text_%j.out" "$REPO/slurm/bench5.sbatch")
echo "Submitted b5-text, job $id"
