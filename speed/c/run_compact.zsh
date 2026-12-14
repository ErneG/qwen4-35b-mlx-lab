#!/bin/zsh
set -e
lane_dir=tools/local-llm/speed/c
result_dir=tools/local-llm/results
lane_python="$HOME/models/rt/venv-speed-c/bin/python"
base=(--batch 384 --state q8 --output "$result_dir/speed-c-compact.jsonl")
pruned=(--calibration "$result_dir/speed-c-surgery.jsonl" --routes 4)
"$lane_python" -u "$lane_dir/compact_moe.py" "${base[@]}" --routes 8
"$lane_python" -u "$lane_dir/compact_moe.py" "${base[@]}" "${pruned[@]}"
"$lane_python" -u "$lane_dir/compact_moe.py" "${base[@]}" --routes 8
"$lane_python" -u "$lane_dir/compact_moe.py" "${base[@]}" "${pruned[@]}" --fit "$lane_dir/build/expert-scale.safetensors"
"$lane_python" -u "$lane_dir/compact_moe.py" "${base[@]}" --routes 8
