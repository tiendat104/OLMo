#!/bin/bash
# ETD-k4 smoke test: prove the run can start, SAVE a sharded checkpoint and RESUME from it before
# committing days of NPU time to it. (A 2-loop run once lost 5 hours to a save path that had never
# been exercised, so a smoke that only takes a few steps is not a smoke.)
#
# Three phases, all in a throwaway save folder so the real run's checkpoints are never touched:
#   A  steps 1-4 from the stage-1 checkpoint, sharded save every 2 steps, unsharded at 4
#   B  resume from the step-4 sharded save and run to step 6   <- the part that actually matters
#   C  one step at micro-batch 2, which is what the real run tries first
#
#   bash scripts/smoke_etd_k4_npu.sh          # ~20-30 min on 2 NPUs
#   NPUS=0,1 PORT=62000 bash scripts/smoke_etd_k4_npu.sh
set -uo pipefail
cd "$(dirname "$0")/.."

NPUS=${NPUS:-2,3}
PORT=${PORT:-61000}
RANKS=$(awk -F, '{print NF}' <<< "$NPUS")
STAMP=$(date '+%Y%m%d_%H%M%S')
RUN=running/ETD_k4_smoke_${STAMP}
LOG=running/ETD_k4_smoke_${STAMP}.log

mkdir -p running
exec > >(tee -a "$LOG") 2>&1

echo "===== ETD-k4 smoke ====="
echo "= host: $(hostname)   started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "= NPUs: ${NPUS} (${RANKS} ranks)   port: ${PORT}   throwaway save folder: ${RUN}"

source scripts/_etd_k4_env.sh   # sets CFG and PATH/PYTHONPATH; exits here if the config is missing

run_phase () {                  # run_phase <name> <stop_at> <micro-batch> [extra flags...]
    local NAME=$1 STOP=$2 MB=$3; shift 3
    echo
    echo "########## phase ${NAME}: to step ${STOP} at micro-batch ${MB} ##########"
    WANDB_MODE=offline ASCEND_RT_VISIBLE_DEVICES=$NPUS HCCL_IF_BASE_PORT=$PORT \
        torchrun --standalone --nproc_per_node=$RANKS scripts/train.py "$CFG" \
        --run_name=ETD_k4_smoke \
        --save_folder=$RUN \
        --save_overwrite=true \
        --device_train_microbatch_size=$MB \
        --fused_loss=false \
        --data.num_workers=0 \
        --data.pin_memory=false \
        '--evaluators=[]' \
        --save_interval_ephemeral=2 \
        --save_interval_unsharded=4 \
        --stop_at=$STOP "$@"
    return $?
}

START=$(date +%s)

run_phase A 4 1
RC_A=$?
echo "= phase A exit code: ${RC_A}"
echo "= saved so far:"; ls -d $RUN/step* 2>/dev/null | sort -V || echo "  (none)"

# phase A should leave both step4 (ephemeral, sharded) and step4-unsharded: the unsharded save does
# not prune ephemerals, and find_latest_checkpoint prefers sharded at the same step, so the resume
# below exercises the sharded path.
SHARDED=$(ls -d $RUN/step[0-9]* 2>/dev/null | grep -v -- '-unsharded$' | sort -V | tail -1)
echo "= latest sharded checkpoint: ${SHARDED:-<none>}"

RC_B=1
RC_C=1
if [ "$RC_A" -eq 0 ] && [ -n "$SHARDED" ]; then
    run_phase B 6 1 --try_load_latest_save
    RC_B=$?
    echo "= phase B exit code: ${RC_B}"
    if [ "$RC_B" -eq 0 ]; then
        run_phase C 7 2 --try_load_latest_save
        RC_C=$?
        echo "= phase C exit code: ${RC_C}"
    fi
fi

echo
echo "########## verdict ##########"
# A resume is only real if the trainer said so and picked up where it stopped. ETD-k2's own logs
# show exactly this on every resume:  "Setting load path to local checkpoint running/.../step50"
# followed by [step=51/23842,epoch=0] -- so check for the message, that the path it chose is the
# SHARDED directory (no -unsharded suffix: that is the path the real run leans on between its
# 500-step unsharded saves), and that phase B's first step is 5 rather than 1.
B_TEXT=$(awk '/^########## phase B:/{f=1} /^########## phase C:/{f=0} f' "$LOG")
RESUME_FROM=$(echo "$B_TEXT" | grep -o 'Setting load path to local checkpoint .*' | head -1 | awk '{print $NF}')
B_FIRST=$(echo "$B_TEXT" | grep -o '\[step=[0-9]*/' | head -1 | tr -dc '0-9')
RESUMED=no
[ -n "$RESUME_FROM" ] && [ "${B_FIRST:-0}" = "5" ] && RESUMED=yes
SHARDED_RESUME=no
case "$RESUME_FROM" in *-unsharded) ;; */step[0-9]*) SHARDED_RESUME=yes ;; esac
NANS=$(grep -ciE 'CrossEntropyLoss=(nan|inf)' "$LOG")

printf '%-36s %s\n' "phase A (fresh start, 4 steps):" "$([ "$RC_A" -eq 0 ] && echo PASS || echo "FAIL (exit $RC_A)")"
printf '%-36s %s\n' "sharded save written:" "$([ -n "$SHARDED" ] && echo "PASS ($SHARDED)" || echo FAIL)"
printf '%-36s %s\n' "unsharded save written:" "$(ls -d $RUN/step*-unsharded >/dev/null 2>&1 && echo PASS || echo FAIL)"
printf '%-36s %s\n' "phase B (resume to step 6):" "$([ "$RC_B" -eq 0 ] && echo PASS || echo "FAIL (exit $RC_B)")"
printf '%-36s %s\n' "resume loaded a checkpoint:" "${RESUME_FROM:-FAIL -- no \"Setting load path\" message}"
printf '%-36s %s\n' "  ... and it was the sharded one:" "$([ "$SHARDED_RESUME" = yes ] && echo PASS || echo "FAIL -- the sharded path is untested")"
printf '%-36s %s\n' "  ... and it continued at step 5:" "$([ "${B_FIRST:-0}" = 5 ] && echo PASS || echo "FAIL -- first step was ${B_FIRST:-none}, so it restarted")"
printf '%-36s %s\n' "losses finite:" "$([ "$NANS" -eq 0 ] && echo PASS || echo "FAIL -- $NANS nan/inf losses")"
printf '%-36s %s\n' "micro-batch 2 fits:" "$([ "$RC_C" -eq 0 ] && echo PASS || echo "NO (exit $RC_C) -- run with MBS=1")"
echo
echo "= per-step loss and speed (ETD-k2 opened at loss ~2.26 and ~10,600 tok/s per device):"
awk '
  /\[step=[0-9]+\/[0-9]+,epoch=/ { match($0, /step=[0-9]+/); s = substr($0, RSTART+5, RLENGTH-5); l = "?" }
  /train\/CrossEntropyLoss=/      { split($0, a, "="); l = a[2] }
  /throughput\/device\/tokens_per_second=/ { split($0, a, "="); printf "  step %-4s loss %-8s %s tok/s per device\n", s, l, a[2] }
' "$LOG" || echo "  (nothing logged)"
echo
if [ "$RC_A" -eq 0 ] && [ "$RC_B" -eq 0 ] && [ "$RESUMED" = yes ] && [ "$SHARDED_RESUME" = yes ] && [ "$NANS" -eq 0 ]; then
    echo "SMOKE PASSED. Start the real run with:"
    [ "$RC_C" -eq 0 ] && echo "  bash scripts/run_etd_k4_npu.sh" \
                      || echo "  MBS=1 bash scripts/run_etd_k4_npu.sh      # micro-batch 2 did not fit"
else
    echo "SMOKE FAILED -- do NOT start the real run. Send me ${LOG}."
fi
echo
echo "= done: $(date '+%Y-%m-%d %H:%M:%S')   duration: $(( ($(date +%s) - START) / 60 ))m"
echo "= the smoke checkpoints are scratch; delete them when you are done:  rm -rf ${RUN}"
echo "Log: $LOG"
sleep 1          # let the tee in the process substitution flush before the shell exits
