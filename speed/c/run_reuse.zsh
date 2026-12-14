#!/bin/zsh
set -e
lane_dir=tools/local-llm/speed/c
result_dir=tools/local-llm/results
lane_python="$HOME/models/rt/venv-speed-c/bin/python"
"$lane_python" -u "$lane_dir/moe_surgery.py" --batch 256 --sequence control reuse-next control --output "$result_dir/speed-c-reuse.jsonl"
"$lane_python" -u "$lane_dir/surgery_quality.py" --batch 100 --ref "$lane_dir/build/stock-top64.safetensors" --modes reuse-next --output "$result_dir/speed-c-quality.jsonl"
