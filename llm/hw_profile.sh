# Sourced by run_all.sh / gpu_smoke.sh. Picks memory-dependent settings from the GPU's VRAM.
# Only MICRO-batch sizes and vLLM memory fractions change between GPUs. Effective batch sizes, LRs, steps and the
# eval protocol are identical, so results from a 5080 and a 5090 (or an H100) are directly comparable.
# Every value can be overridden from the environment, e.g. GRPO_MICRO=2 bash llm/run_all.sh

_gpu=${CUDA_VISIBLE_DEVICES:-0}; _gpu=${_gpu%%,*}
if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$_gpu" | head -1 | tr -d ' ')
  GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$_gpu" | head -1)
else
  VRAM_MB=0; GPU_NAME=cpu
fi

if   [ "$VRAM_MB" -ge 60000 ]; then GPU_CLASS=80g   # A100/H100 (plan's reference)
elif [ "$VRAM_MB" -ge 28000 ]; then GPU_CLASS=32g   # RTX 5090
elif [ "$VRAM_MB" -ge 14000 ]; then GPU_CLASS=16g   # RTX 5080
else GPU_CLASS=small; fi

case $GPU_CLASS in
  80g)   d_sft=8; d_grpo=16; d_vllm=0.30; d_eval=0.60; d_gen=0.85; d_sleep=0 ;;
  32g)   d_sft=8; d_grpo=8;  d_vllm=0.30; d_eval=0.50; d_gen=0.80; d_sleep=0 ;;
  16g)   d_sft=4; d_grpo=2;  d_vllm=0.25; d_eval=0.50; d_gen=0.75; d_sleep=1 ;;
  *)     d_sft=2; d_grpo=1;  d_vllm=0.20; d_eval=0.40; d_gen=0.60; d_sleep=1 ;;
esac
# SFT_MICRO: sequences per forward (effective batch stays 32 via grad accumulation)
# GRPO_MICRO: completions per forward (effective 256 completions/step stays fixed)
# GRPO_VLLM_MEM: fraction of TOTAL VRAM vLLM may take in colocate mode
# VLLM_SLEEP: offload vLLM weights/KV to CPU during the optimizer phase (TRL vllm_enable_sleep_mode)
# EVAL_GPU_MEM / GEN_GPU_MEM: vLLM fraction for evaluation and data generation (each in its own process)
export SFT_MICRO=${SFT_MICRO:-$d_sft}
export GRPO_MICRO=${GRPO_MICRO:-$d_grpo}
export GRPO_VLLM_MEM=${GRPO_VLLM_MEM:-$d_vllm}
export VLLM_SLEEP=${VLLM_SLEEP:-$d_sleep}
export EVAL_GPU_MEM=${EVAL_GPU_MEM:-$d_eval}
export GEN_GPU_MEM=${GEN_GPU_MEM:-$d_gen}
export GPU_CLASS GPU_NAME VRAM_MB
echo "[hw_profile] $GPU_NAME (${VRAM_MB} MB, class $GPU_CLASS): SFT_MICRO=$SFT_MICRO GRPO_MICRO=$GRPO_MICRO" \
     "GRPO_VLLM_MEM=$GRPO_VLLM_MEM VLLM_SLEEP=$VLLM_SLEEP EVAL_GPU_MEM=$EVAL_GPU_MEM GEN_GPU_MEM=$GEN_GPU_MEM" >&2
