#!/bin/bash
# Keep the client separate from server lifecycle management.
set -eu
port="${PORT:-8300}"
curl -fsS --max-time 3 "http://127.0.0.1:$port/v1/models" >/dev/null || {
  echo "Start the intended local model on port $port first. See BUILD.md." >&2
  exit 1
}
