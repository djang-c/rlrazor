#!/usr/bin/env bash
# PLAN §5.3 second half: the REAL model with tiny budgets on the GPU. Validates vLLM colocate GRPO, 1-0 REINFORCE,
# SFT with fp32 master weights, the isolated eval stages and lm-eval on this card. ~10-20 min.
# Writes to smoke_gpu/ (separate from runs/ so it never enters the analysis).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
source llm/hw_profile.sh
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
W=smoke_gpu; mkdir -p $W data
export HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
python llm/check_env.py
[ -f data/sft_gold.jsonl ] || python llm/make_data.py gsm8k --out data
echo "== SFT 5 steps"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python llm/train_sft.py --model $MODEL --data data/sft_gold.jsonl \
  --out $W/sft --lr 1e-5 --max_steps 5 --micro_bs $SFT_MICRO --save_every 3
echo "== GRPO 2 steps (vLLM colocate, mem $GRPO_VLLM_MEM, sleep $VLLM_SLEEP)"
python llm/train_grpo.py --model $MODEL --out $W/grpo --lr 2e-6 --max_steps 2 --n_task 64 \
  --micro_bs $GRPO_MICRO --vllm_mem $GRPO_VLLM_MEM --vllm_sleep $VLLM_SLEEP --reward_noise 0.1
echo "== 1-0 REINFORCE 2 steps"
python llm/train_grpo.py --model $MODEL --out $W/rft --lr 2e-6 --max_steps 2 --n_task 64 \
  --micro_bs $GRPO_MICRO --vllm_mem $GRPO_VLLM_MEM --vllm_sleep $VLLM_SLEEP --one_zero
echo "== eval (each stage in its own process)"
for d in $W/sft/checkpoint-3 $W/grpo; do
  python llm/evaluate.py --model $d --base $MODEL --n_gsm8k 50 --n_kl 20 --bench_limit 20 --mmlu_limit 2 \
    --gpu_mem $EVAL_GPU_MEM --cache $W/cache --out $d/metrics.json
done
python llm/evaluate.py --model $MODEL --base $MODEL --force_kl --skip gsm8k,bench --n_kl 20 --cache $W/cache --out $W/kl_self.json
python - <<PY
import json
for p in ["$W/sft/checkpoint-3/metrics.json", "$W/grpo/metrics.json", "$W/kl_self.json"]:
    m = json.load(open(p)); m.pop("protocol", None); print(p, m)
assert abs(json.load(open("$W/kl_self.json"))["kl_fwd"]) < 1e-6
PY
echo "peak memory is fine if nothing OOMed above. GPU SMOKE TEST PASSED on $GPU_NAME ($GPU_CLASS)"
