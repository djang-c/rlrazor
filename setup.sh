#!/usr/bin/env bash
# One-time environment setup on the Linux training box (RTX 5080 16 GB / RTX 5090 32 GB, Blackwell sm_120).
#
#   bash setup.sh            # creates .venv, installs pinned-at-install-time deps, writes requirements.lock
#   source .venv/bin/activate && python llm/check_env.py
#
# Blackwell consumer cards need: NVIDIA driver >= 570, CUDA >= 12.8 builds of torch (sm_120 kernels),
# and a vLLM wheel built against that torch. We let vLLM choose its torch (it pins one) via uv's
# --torch-backend=auto, which picks the CUDA index matching the installed driver, then install
# everything else into the same env without touching torch.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-3.12}

echo "== GPU / driver"
if ! command -v nvidia-smi >/dev/null; then echo "nvidia-smi not found: install the NVIDIA driver (>=570) first"; exit 1; fi
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "$DRV" -lt 570 ]; then echo "driver $DRV < 570: Blackwell (sm_120) needs CUDA 12.8+ => driver >= 570"; exit 1; fi

echo "== uv + venv (python $PY)"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv ] || uv venv --python "$PY" .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo "== vLLM + TRL (vLLM pins torch; --torch-backend=auto selects the cu128+/cu129/cu130 wheel for this driver)"
uv pip install --torch-backend=auto "trl[vllm]>=0.23"

echo "== the rest (never re-resolves torch)"
uv pip install --torch-backend=auto \
  "transformers>=4.56" datasets accelerate peft \
  "lm-eval[ifeval]>=0.4.8" evaluate \
  matplotlib pandas scipy pytest

echo "== lock"
uv pip freeze > requirements.lock
python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "archs", torch.cuda.get_arch_list())
assert torch.cuda.is_available(), "CUDA not available to torch"
cap = torch.cuda.get_device_capability()
print("device", torch.cuda.get_device_name(), "capability", cap)
if cap >= (12, 0):
    assert any(a in torch.cuda.get_arch_list() for a in ("sm_120", "sm_120a", "compute_120")), \
        "this torch build has no sm_120 kernels: reinstall with a CUDA >= 12.8 wheel"
EOF
python -c "import nltk; nltk.download('punkt_tab', quiet=True); nltk.download('punkt', quiet=True)" || true  # IFEval

cat <<'EOF'

Setup done. Next:
  source .venv/bin/activate
  huggingface-cli login            # if the HF Hub needs auth on this box
  python llm/check_env.py          # versions, GPU class, TRL/vLLM API fields this code relies on
  python -m pytest tests -q        # answer-extraction + 1-0 REINFORCE unit tests
  bash llm/smoke_test/smoke.sh     # CPU pipeline smoke test (tiny random model)
  bash llm/smoke_test/gpu_smoke.sh # real model, tiny budgets: validates vLLM colocate + lm-eval on this GPU
EOF
