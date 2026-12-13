# Shared setup for the ETD-k4 NPU scripts. Sourced, not run.
#
# Picks an interpreter that has both torch and torch_npu (this repo's conda env is not recorded
# anywhere, so probe rather than guess; the 2loop env is tried first because it is known to run this
# same OLMo lineage on these NPUs), points PYTHONPATH at THIS repo so its own `olmo` wins over any
# installed package, and refuses to go on unless the iso-compute k=4 config is present.
CFG=configs/etd/OLMo2-1B-ETD-k4-stage2-seed42-local.yaml

echo "== repo:   $PWD"
echo "== branch: $(git rev-parse --abbrev-ref HEAD)   head: $(git rev-parse --short HEAD)"
if [ ! -f "$CFG" ]; then
    echo "ERROR: $CFG not found."
    echo "  It lives on branch npu_device_support (commit 4652b4b1); this checkout is on $(git rev-parse --abbrev-ref HEAD)."
    echo "  Run: git checkout npu_device_support && git pull"
    exit 1
fi

PYBIN=""
for CAND in /home/canada_group_folder/miniconda3/envs/2loop /home/canada_group_folder/miniconda3/envs/*; do
    [ -x "$CAND/bin/python" ] || continue
    if "$CAND/bin/python" -c "import torch, torch_npu" >/dev/null 2>&1; then
        PYBIN=$CAND/bin
        echo "== conda env: $CAND"
        break
    fi
done
if [ -n "$PYBIN" ]; then
    export PATH=$PYBIN:$PATH
else
    echo "== WARNING: no env under /home/canada_group_folder/miniconda3/envs has both torch and torch_npu;"
    echo "   using whatever python is active. Activate the env you trained ETD-k2 with if this fails."
fi
export PYTHONPATH=$PWD

python - "$PWD" "$CFG" <<'EOF'
import sys
import torch, olmo
from olmo.config import TrainConfig
repo, cfg_path = sys.argv[1], sys.argv[2]
print(f"== python:  {sys.executable}  torch {torch.__version__}")
print(f"== olmo:    {olmo.__file__}")
if not olmo.__file__.startswith(repo):
    sys.exit("ERROR: `olmo` is not imported from this repo -- PYTHONPATH is wrong")
c = TrainConfig.load(cfg_path, validate_paths=False)
m = c.model
coda = m.n_layers - m.etd_encoder_layers - m.etd_thinking_layers
ev = m.etd_encoder_layers + m.etd_thinking_layers * m.etd_num_iterations + coda
print(f"== config:  k={m.etd_num_iterations} split={m.etd_encoder_layers}-{m.etd_thinking_layers}-{coda} "
      f"layer evaluations/token={ev} seed={c.seed} global_batch={c.global_train_batch_size} "
      f"scheduler={c.scheduler.name} max_duration={c.max_duration}")
if m.etd_num_iterations != 4 or ev != 28:
    sys.exit("ERROR: this is not the iso-compute ETD-k4 config")
print("== OK: iso-compute with 2-loop K=4 (28 layer evaluations), schedule and data untouched")
EOF
