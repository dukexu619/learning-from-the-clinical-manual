#!/bin/bash
# Submit the matched comparisons from a login node.
#   bash submit_bench4.sh check | sleep | dr | skin | budget | all | all-budget | collect
set -eo pipefail
umask 077
export REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO/src"
mode=${1:-check}
requested=$mode
source "$REPO/slurm/bench4_env.sh"
case "$mode" in
  check)
    echo "[preflight] offline, no jobs. BENCH_DIR=$BENCH_DIR  output=$BENCH4_OUT"
    python -B bench4_tests.py
    python -B bench4.py check
    squeue -u "$USER" -o "%.18i %.15j %.9T %.10M %R" | awk 'NR==1 || /b4-/'
    exit 0 ;;
  audit|collect) mode=collect ;;
  core) mode=sleep ;;
  all|all-budget) ;;
  sleep|dr|skin|budget) ;;
  *) echo "Use check, audit, core, all, all-budget, sleep, dr, skin, budget or collect" >&2; exit 2 ;;
esac
mkdir -p "$BENCH4_OUT" "$BENCH4_OUT/../logs"
exec 9>"$BENCH4_OUT/.submit.lock"
flock -n 9 || { echo "Another submission is checking cache state"; exit 1; }
jobs=$(squeue -h -u "$USER" -o '%j')
if grep -q '^b4-' <<<"$jobs"; then
  echo "Bench4 job already active. Wait for completion before the next stage."
  exit 0
fi
python -B bench4_tests.py

preflight() {
  local task=$1 rc=0
  if [[ $task == collect ]]; then
    python -B bench4_collect.py --needed
    return $?
  fi
  python -B bench4.py need "$task" || rc=$?
  if [[ $rc == 11 ]]; then
    "$VLM2_ENV/bin/python" -B -c 'import importlib.util as u; assert all(u.find_spec(n) for n in ("vllm","transformers","PIL","huggingface_hub","pandas"))' || return $?
  elif [[ $rc != 0 ]]; then
    return "$rc"
  fi
  if [[ $task == sleep ]]; then
    python -B -c 'import torch'
  else
    python -B -c 'import torch, torchvision.models'
  fi
}

submit() {
  local task=$1 dependency=${2:-} time result
  local -a resources deps=()
  case $task in
    collect) resources=(-p rome -c 4 -t 01:30:00) ;;
    sleep|dr|skin|budget)
      case $task in
        sleep) time=03:00:00 ;;
        dr) time=04:00:00 ;;
        skin|budget) time=08:00:00 ;;
      esac
      resources=(-p gpu_h100 --gpus-per-node=1 -c 16 -t "$time") ;;
  esac
  if [[ -n $dependency ]]; then
    deps=("--dependency=$dependency" --kill-on-invalid-dep=yes)
  fi
  result=$(sbatch --parsable -J "b4-$task" "${resources[@]}" "${deps[@]}" --chdir="$PWD" \
      -o "$BENCH4_OUT/../logs/${task}_%j.out" "$REPO/slurm/bench4.sbatch" "$task") || return $?
  id=${result%%;*}
  echo "Submitted $task job $id${dependency:+ (dependency $dependency)}"
}

if [[ $mode == all || $mode == all-budget ]]; then
  tasks=(sleep dr skin)
  if [[ $mode == all-budget ]]; then tasks+=(budget); fi
  dep=
  for task in "${tasks[@]}"; do
    echo "[preflight] $task"
    rc=0
    preflight "$task" || rc=$?
    case $rc in
      0)
        if submit "$task" "$dep"; then dep="afterany:$id"; else echo "BLOCKED $task: sbatch failed" >&2; fi ;;
      10) echo "DONE $task: all seeds complete" ;;
      *) echo "BLOCKED $task: see preflight above" >&2 ;;
    esac
  done
  if [[ -z $dep ]]; then
    rc=0
    preflight collect || rc=$?
    if [[ $rc == 10 ]]; then echo "Report current. No job."; exit 0; fi
    if [[ $rc != 0 ]]; then exit "$rc"; fi
  fi
  submit collect "$dep"
  exit 0
fi

rc=0
preflight "$mode" || rc=$?
if [[ $rc == 10 ]]; then
  echo "DONE $mode. No job."
  if [[ $requested != core ]]; then exit 0; fi
  mode=collect
  rc=0
  preflight "$mode" || rc=$?
  if [[ $rc == 10 ]]; then echo "Report current. No job."; exit 0; fi
fi
if [[ $rc != 0 ]]; then exit "$rc"; fi
submit "$mode"
if [[ $requested == core && $mode == sleep ]]; then submit collect "afterok:$id"; fi
