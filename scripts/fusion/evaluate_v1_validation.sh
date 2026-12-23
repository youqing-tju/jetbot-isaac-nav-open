#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 5 ] || [ "$#" -gt 6 ] || { [ "$#" -eq 6 ] && [ "$6" != "--joint" ]; }; then
  echo "usage: $0 MODE MODEL OUTPUT_DIR LABEL TRACE_ROOT [--joint]" >&2
  exit 2
fi

mode=$1
model=$2
output_dir=$3
label=$4
trace_root=$5
joint=()
if [ "$#" -eq 6 ]; then
  joint=(--joint)
fi
if [[ "$mode" != "lidar" && "$mode" != "depth" ]]; then
  echo "MODE must be lidar or depth" >&2
  exit 2
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
export LAB_PYTHON=${LAB_PYTHON:-/home/admin/isaacsim/python.sh}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1

run_evaluation() {
  local task_file=$1
  local output=$2
  local traces=$3
  shift 3
  OMNI_KIT_ALLOW_ROOT=1 "$LAB_PYTHON" isaaclab_ext/evaluate_office_fusion.py \
    --mode "$mode" \
    --model "$model" \
    --task-file "$task_file" \
    --out "$output" \
    --trace-dir "$traces" \
    --seed 1 \
    --headless \
    --enable_cameras \
    "${joint[@]}" \
    "$@"
}

check_evaluation() {
  local task_file=$1
  local report=$2
  local options=()
  if [ "${#joint[@]}" -gt 0 ]; then
    options=(--joint-model "$model" --task-file "$task_file")
  fi
  "$LAB_PYTHON" -m office_nav.checks.check_fusion_evaluation --report "$report" "${options[@]}"
}

mkdir -p "$output_dir" "$trace_root"
dynamic_report="$output_dir/eval_${label}_dynamic.json"
run_evaluation \
  office_nav/configs/fusion/dynamic_validation.json \
  "$dynamic_report" \
  "$trace_root/$label/dynamic"
check_evaluation office_nav/configs/fusion/dynamic_validation.json "$dynamic_report"

for split in v1 composite; do
  report="$output_dir/eval_${label}_${split}.json"
  for index in 0 1 2; do
    extra=()
    if [ "$index" -gt 0 ]; then
      extra=(--append)
    fi
    run_evaluation \
      "office_nav/configs/fusion/${split}_validation.json" \
      "$report" \
      "$trace_root/$label/$split" \
      --fixed-task-index "$index" \
      "${extra[@]}"
  done
  check_evaluation "office_nav/configs/fusion/${split}_validation.json" "$report"
done
