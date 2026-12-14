#!/bin/bash
# Keep a single batch on the GPU. Yield the lock between batches.
set -eu
umask 077
cd "$(dirname "$0")/.."
root=$1
[[ "$root" == /* && -d "$root" ]] || { echo "Use an absolute run directory" >&2; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$root/logs" "$HOME/models/rt"
export OPENCV_FOR_THREADS_NUM=1 OPENCV_FFMPEG_THREADS=1
fails=0
video_fails=0
round=0
text_done=0
video_done=0
while true; do
  if [[ -e "$root/STOP" ]]; then exit 0; fi
  if [[ -e "$root/PAUSE" ]]; then sleep 30; continue; fi
  if ! PYTHONPATH=serving-hillclimb python3 -c 'from paired import available; available(start=True)' >/dev/null 2>&1; then
    sleep 60
    continue
  fi
  if [[ "$text_done" = 1 && ( "$video_done" = 1 || ! -e "$root/VIDEO" ) ]]; then exit 0; fi
  if [[ -e "$root/VIDEO" && "$video_done" = 0 && ( "$text_done" = 1 || $((round%4)) = 3 ) ]]; then
    rc=0
    log="$root/logs/vision-$(date +%Y%m%d-%H%M%S)-$$.log"
    ./bin/gpu-lock --try python3 -u serving-hillclimb/video_exam.py "$root" --items 4 >"$log" 2>&1 || rc=$?
    printf 'vision exit %s %s\n' "$rc" "$log"
    case "$rc" in
      0) video_fails=0 ;;
      10) video_done=1 ;;
      75) sleep 60; continue ;;
      *) video_fails=$((video_fails+1))
         if [[ "$video_fails" -ge 3 ]]; then
           echo "Video run paused after errors. See vision logs."
           video_done=1
         fi
         sleep 90 ;;
    esac
    round=$((round+1))
    sleep 5
    continue
  fi
  stamp=$(date +%Y%m%d-%H%M%S)
  log="$root/logs/session-$stamp-$$.log"
  rc=0
  ./bin/gpu-lock --try python3 -u serving-hillclimb/exam_run.py "$root" run >"$log" 2>&1 || rc=$?
  printf '%s exit %s %s\n' "$stamp" "$rc" "$log"
  case "$rc" in
    0) fails=0; round=$((round+1)); sleep 5 ;;
    10) echo "Text generations complete. Check grading separately."; text_done=1 ;;
    11) echo "Missing cases after three interruptions. Inspect status and logs."; exit 11 ;;
    75) sleep 60 ;;
    *) fails=$((fails+1))
       if [[ "$fails" -ge 6 ]]; then echo "Repeated failures. Check logs."; exit "$rc"; fi
       sleep 90 ;;
  esac
done
