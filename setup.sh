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

echo "== host compilers (Triton and FlashInfer compile kernels at first use)"
# Use the system toolchain: conda/pixi compilers earlier on PATH cannot find Ubuntu's multiarch Python
# headers or libcuda, which breaks Triton's helper build and FlashInfer's link step.
for t in gcc g++; do
  if [ ! -x /usr/bin/$t ]; then echo "/usr/bin/$t not found: sudo apt install -y build-essential"; exit 1; fi
done

echo "== uv + venv (python $PY)"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv ] || uv venv --python "$PY" .venv
# shellcheck disable=SC1091
source .venv/bin/activate
PYINC=$(python -c "import sysconfig; print(sysconfig.get_paths()['include'])")
if [ ! -f "$PYINC/Python.h" ]; then
  echo "$PYINC/Python.h not found: Triton needs Python headers. sudo apt install -y python$PY-dev"; exit 1
fi

echo "== vLLM + TRL (vLLM pins torch; --torch-backend=auto selects the cu128+/cu129/cu130 wheel for this driver)"
uv pip install --torch-backend=auto "trl[vllm]>=0.23"

echo "== the rest (never re-resolves torch)"
uv pip install --torch-backend=auto \
  "transformers>=4.56" datasets accelerate peft \
  "lm-eval[ifeval]>=0.4.8" evaluate \
  matplotlib pandas scipy pytest

echo "== CUDA compiler toolchain matched to torch (FlashInfer JIT-compiles vLLM's sampling kernels)"
# uv resolves the newest nvidia-cuda-nvcc/nvvm/crt, but FlashInfer's CCCL refuses to compile when nvcc's version
# differs from the CUDA runtime headers torch was built with, and a newer nvvm emits PTX the older ptxas rejects.
TORCH_CUDA=$(python -c "import torch; print(torch.version.cuda)")
case $TORCH_CUDA in
  13.*) uv pip install "nvidia-cuda-nvcc==$TORCH_CUDA.*" "nvidia-nvvm==$TORCH_CUDA.*" "nvidia-cuda-crt==$TORCH_CUDA.*" ;;
  *) echo "torch CUDA $TORCH_CUDA: toolchain pinning here only covers CUDA 13 pip packages; check nvcc matches"; ;;
esac
CUDA_PIP=$(python -c "import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], 'cu' + '$TORCH_CUDA'.split('.')[0]))")
if [ -x "$CUDA_PIP/bin/nvcc" ]; then
  # FlashInfer links against $CUDA_HOME/lib64 with -lcudart; the pip toolkit has lib/ and only libcudart.so.<major>
  ln -sfn lib "$CUDA_PIP/lib64"
  CUDART=$(cd "$CUDA_PIP/lib" && ls libcudart.so.* | head -1)
  ln -sf "$CUDART" "$CUDA_PIP/lib/libcudart.so"
fi

echo "== environment in .venv/bin/activate"
MARK="# >>> rlrazor env >>>"
if ! grep -qF "$MARK" .venv/bin/activate; then
  cat >> .venv/bin/activate <<EOF
$MARK
# system compilers for Triton/FlashInfer JIT builds (see setup.sh)
export CC=/usr/bin/gcc CXX=/usr/bin/g++
# pip CUDA toolkit, version-matched to torch; FlashInfer finds it via \`which nvcc\`
if [ -x "\$VIRTUAL_ENV/${CUDA_PIP#"$PWD/.venv/"}/bin/nvcc" ]; then
  export CUDA_HOME="\$VIRTUAL_ENV/${CUDA_PIP#"$PWD/.venv/"}"
  export PATH="\$CUDA_HOME/bin:\$PATH"
fi
# lm-eval initializes CUDA before vLLM starts its engine; a forked engine then fails
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# <<< rlrazor env <<<
EOF
fi
# shellcheck disable=SC1091
source .venv/bin/activate
echo "nvcc: $(nvcc --version | tail -1)  CUDA_HOME=${CUDA_HOME:-unset}"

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

Running unattended (nohup, CI, background jobs)? Redirect stdin: `bash llm/run_all.sh </dev/null`.
Training hangs at 0% CPU when stdin is an open pipe nothing writes to.
EOF
