#!/bin/bash
# Matched comparisons, one stage per job. Submitted by submit_bench4.sh.
set -eo pipefail
umask 077
source "$REPO/slurm/bench4_env.sh"
cd "$REPO/src"
exec 8>"$BENCH4_OUT/.run.lock"
flock -n 8 || { echo "Blocked concurrent execution"; exit 1; }
echo "$(date -u) job=$SLURM_JOB_ID mode=$1"
if [[ $1 == collect ]]; then
  python -Bu bench4_collect.py
  exit
fi
rc=0
python -B bench4.py need "$1" || rc=$?
if [[ $rc == 10 ]]; then exit 0; fi
if [[ $rc == 11 ]]; then
  (conda activate "$VLM2_ENV"; python -Bu bench4.py infer "$1")
elif [[ $rc != 0 ]]; then
  exit "$rc"
fi
python -Bu bench4.py fit "$1"
echo "Finished $1. Run collect when all desired stages are complete."
