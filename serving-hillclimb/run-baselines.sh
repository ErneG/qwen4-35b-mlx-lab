#!/bin/bash
# Wait once for a free machine. Do not retry if interactive work resumes.
set -eu
cd "$(dirname "$0")"
python3 paired.py --wait-minutes 120
python3 paired.py --reference updated --budget 1024
