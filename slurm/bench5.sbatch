#!/bin/bash
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 04:00:00
# Text benchmark: smoke test, teacher on the test splits, five-seed students, report. Resubmit to resume.
set -eo pipefail
source "$REPO/slurm/bench5_env.sh"
cd "$REPO/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi -L
echo "=== smoke test of every stage ==="
(export BENCH5_OUT="${TMPDIR:-/tmp}/b5-smoke-$SLURM_JOB_ID" PUBMED_PSEUDO=none MEDABS_PSEUDO=none
 python -u bench5_text.py teacher --dry_run --limit 400
 python -u bench5_text.py student --limit 64 --epochs 1 --seeds 0 1
 python -u bench5_text.py collect --seeds 0 1 --nboot 50 > /dev/null)
echo "=== teacher ==="
if python -c 'import vllm' 2>/dev/null; then python -u bench5_text.py teacher
else (conda activate "$VLM2_ENV"; python -u bench5_text.py teacher); fi
echo "=== students ==="
python -u bench5_text.py student
echo "=== report ==="
python -u bench5_text.py collect
