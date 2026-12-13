#!/bin/bash
# ETD-k4 mid-training on the NPU server: the iso-compute opponent of the 2-loop at K=4.
#
# Both run 7 + 4x4 + 5 = 28 layer evaluations per token, where ETD-k2 runs 20, so k=4 is the fair
# comparison. ETD keeps per-iteration K/V (224 KB/token against the 2-loop's 128 KB) -- the trade the
# 2-loop claims to win. Same recipe as the ETD-k2 replication run (seed 42, the same 576 data files in
# the same order, global batch 512x4096, linear_with_warmup over max_duration 50e9T, the same stage-1
# step-1907359 start checkpoint), so the per-step losses are paired with it and with the 2-loop runs.
#
# Usage (in this repo, inside tmux so a dropped connection does not kill it):
#   bash scripts/run_etd_k4_npu.sh
#   STOP_AT=2000 NPUS=0,1 MBS="2 1" bash scripts/run_etd_k4_npu.sh     # overridable
#
# Checkpoints: running/ETD_k4_npu (unsharded every 500 steps, sharded every 50).
# Log:         running/ETD_k4_npu_seg<N>.log -- N is the next free number, so relaunching never
#              overwrites an earlier segment (the k=2 run has seg1..seg8).
#
# Stopping and resuming is expected: --try_load_latest_save picks up the latest checkpoint and restores
# the dataloader, so the data order is preserved across launches. --stop_at bounds the run WITHOUT
# touching max_duration, which would change the LR schedule and break the pairing.
#
# Micro-batch: attempt 1 uses 2 (what ETD-k2 used); if it runs out of memory, attempt 2 uses 1. The
# micro-batch only changes gradient-accumulation order, not the global batch or the data.
#
# In-training downstream evaluators are off: they cost time and do not change training. The 4-benchmark
# evaluation is a separate step (scripts/convert_etd_checkpoint.sh + scripts/eval_etd_checkpoint_npu.sh).
set -uo pipefail
cd "$(dirname "$0")/.."

NPUS=${NPUS:-2,3}
PORT=${PORT:-61000}
STOP_AT=${STOP_AT:-3000}
MBS=${MBS:-"2 1"}
RUN=running/ETD_k4_npu
RANKS=$(awk -F, '{print NF}' <<< "$NPUS")

mkdir -p running
SEG=1
while [ -e "running/ETD_k4_npu_seg${SEG}.log" ]; do SEG=$((SEG + 1)); done
LOG=running/ETD_k4_npu_seg${SEG}.log

# everything from here on goes to the terminal AND to the log, as `... | tee` did for ETD-k2
exec > >(tee -a "$LOG") 2>&1

echo "===== ETD-k4 segment ${SEG} ====="
echo "= host: $(hostname)   started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "= NPUs: ${NPUS} (${RANKS} ranks)   port: ${PORT}   stop_at: ${STOP_AT}   micro-batch attempts: ${MBS}"

source scripts/_etd_k4_env.sh   # sets CFG and PATH/PYTHONPATH; exits here if the config is missing

echo "= checkpoints already present:"
ls -d $RUN/step* 2>/dev/null | sort -V || echo "  (none -- this is the first segment)"

START=$(date +%s)
RC=1
for MB in $MBS; do
    echo "===== training to step ${STOP_AT} at micro-batch ${MB} ====="
    WANDB_MODE=offline ASCEND_RT_VISIBLE_DEVICES=$NPUS HCCL_IF_BASE_PORT=$PORT \
        torchrun --standalone --nproc_per_node=$RANKS scripts/train.py "$CFG" \
        --run_name=ETD_k4_npu \
        --save_folder=$RUN \
        --save_overwrite=true \
        --device_train_microbatch_size=$MB \
        --fused_loss=false \
        --data.num_workers=0 \
        --data.pin_memory=false \
        '--evaluators=[]' \
        --save_interval_ephemeral=50 \
        --save_interval_unsharded=500 \
        --try_load_latest_save \
        --stop_at=$STOP_AT
    RC=$?
    [ "$RC" -eq 0 ] && break
    echo "= torchrun exited ${RC} at micro-batch ${MB}; retrying from the latest checkpoint in 2 min"
    sleep 120
done

echo "= torchrun exit code: ${RC} ="
echo "= process ended at: $(date '+%Y-%m-%d %H:%M:%S')   duration: $(( ($(date +%s) - START) / 3600 ))h$(( ((($(date +%s) - START) / 60) % 60) ))m ="
echo "= checkpoints now present: ="
ls -d $RUN/step*-unsharded 2>/dev/null | sort -V || echo "  (none)"
echo "Log: $LOG"
sleep 1          # let the tee in the process substitution flush before the shell exits
exit $RC
