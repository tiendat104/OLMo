#!/bin/bash
# Check on a running (or finished) ETD-k4 training run.
#
#   bash scripts/watch_etd_k4.sh          # one-shot summary of the newest segment
#   bash scripts/watch_etd_k4.sh -f       # follow the live log, Ctrl-C to stop watching
#   bash scripts/watch_etd_k4.sh -l       # just print the path of the newest log
#   bash scripts/watch_etd_k4.sh <log>    # a specific log file (works on the k=2 logs too)
#
# Safe to run while training: it only reads. Ctrl-C in follow mode stops the watching, not the run.
set -uo pipefail
cd "$(dirname "$0")/.."

FOLLOW=no
LOG=""
case "${1:-}" in
    -f|--follow) FOLLOW=yes; LOG=${2:-} ;;
    -l|--log)    LOG=$(ls -t running/ETD_k4_npu_seg*.log 2>/dev/null | head -1)
                 [ -n "$LOG" ] && echo "$LOG" || echo "no running/ETD_k4_npu_seg*.log yet"
                 exit 0 ;;
    -h|--help)   sed -n '2,11p' "$0"; exit 0 ;;
    "")          ;;
    *)           LOG=$1 ;;
esac

# newest by modification time, so a resumed segment that is being written wins
[ -n "$LOG" ] || LOG=$(ls -t running/ETD_k4_npu_seg*.log 2>/dev/null | head -1)
if [ -z "$LOG" ] || [ ! -f "$LOG" ]; then
    echo "No ETD-k4 log found. Expected running/ETD_k4_npu_seg<N>.log -- has the run been started?"
    ls -t running/*.log 2>/dev/null | head -5 | sed 's/^/  other logs here: /'
    exit 1
fi

if [ "$FOLLOW" = yes ]; then
    echo "= following $LOG  (Ctrl-C stops watching, NOT the training)"
    exec tail -n 40 -f "$LOG"
fi

PY=$(command -v python3 || command -v python)
if [ -n "$PY" ]; then
    "$PY" scripts/_etd_k4_progress.py "$LOG" 3000
else
    echo "= no python found; last lines of $LOG:"; tail -n 20 "$LOG"
fi

echo "= saves   $(ls -d running/ETD_k4_npu/step*-unsharded 2>/dev/null | sort -V | tail -3 | tr '\n' ' ')"
echo "=         sharded: $(ls -d running/ETD_k4_npu/step[0-9]* 2>/dev/null | grep -v -- '-unsharded$' | sort -V | tail -1)"
ALIVE=$(pgrep -f 'scripts/train.py' 2>/dev/null | wc -l | tr -d ' ')
echo "= ranks   ${ALIVE} train.py processes alive$([ "$ALIVE" -eq 0 ] && echo '  <-- nothing running' || true)"
echo "= segments in this run:"
for F in $(ls -v running/ETD_k4_npu_seg*.log 2>/dev/null); do
    printf '    %-34s last step %s\n' "$F" "$(grep -o '\[step=[0-9]*/' "$F" | tail -1 | tr -dc '0-9')"
done
