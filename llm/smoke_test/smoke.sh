#!/usr/bin/env bash
# CPU smoke test of every pipeline stage with a tiny random model (no GPU, no Hugging Face downloads).
set -euo pipefail
cd "$(dirname "$0")/.."
W=smoke_test/work; rm -rf $W; mkdir -p $W/data
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
echo "== data"; python make_data.py gsm8k --out $W/data
python smoke_test/make_tiny_model.py $W/tiny $W/data/gsm8k_raw_train.jsonl
M=$W/tiny
python make_data.py self --out $W/data --model $M --backend hf --k 4 --keep 1 --limit 32 --max_tokens 24
# a random model solves ~nothing; seed the self file with a few rows so downstream SFT has data
python - <<EOF
import json; p="$W/data/sft_self_keep1.jsonl"; rows=open(p).read().splitlines()
gold=open("$W/data/sft_gold.jsonl").read().splitlines()[:16]
open(p,"w").write("\n".join(rows+gold)+"\n")
# fake 'general' data: GSM8K questions answered with a fixed sentence (stands in for alpaca in the smoke test)
g=[json.loads(l) for l in open("$W/data/gsm8k_train_prompts.jsonl")][:50]
open("$W/data/general_ext.jsonl","w").write("\n".join(json.dumps({"prompt":[r["prompt"][1]],"completion":[{"role":"assistant","content":"Sure, here is a general answer."}]}) for r in g)+"\n")
EOF
python make_data.py general_self --out $W/data --model $M --backend hf --limit 8 --max_tokens 16
echo "== sft"
python train_sft.py --model $M --data $W/data/sft_gold.jsonl --out $W/runs/sft_gold/lr1e-3 --lr 1e-3 --max_steps 4 --bs 4 --micro_bs 2 --save_every 2 --max_len 256 --n_task 64
python train_sft.py --model $M --data $W/data/sft_self_keep1.jsonl --out $W/runs/sft_self_keep1/lr1e-3 --lr 1e-3 --max_steps 2 --bs 4 --micro_bs 2 --max_len 256
python train_sft.py --model $M --data $W/data/sft_gold_noise0.2.jsonl --general $W/data/general_self.jsonl --mix 0.2 --out $W/runs/mix_self_m0.2/lr1e-3 --lr 1e-3 --max_steps 2 --bs 4 --micro_bs 2 --max_len 256 --n_task 32
echo "== grpo"
python train_grpo.py --model $M --prompts $W/data/gsm8k_train_prompts.jsonl --out $W/runs/grpo/lr1e-5 --lr 1e-5 --max_steps 2 --num_generations 4 --prompts_per_step 2 --micro_bs 4 --max_completion 24 --n_task 16 --reward_noise 0.2 --save_every 1
python train_grpo.py --model $M --prompts $W/data/gsm8k_train_prompts.jsonl --out $W/runs/rft_online/lr1e-5 --lr 1e-5 --max_steps 2 --num_generations 4 --prompts_per_step 2 --micro_bs 4 --max_completion 24 --n_task 16 --one_zero
echo "== eval"
for d in $W/runs/*/*/ $W/runs/sft_gold/lr1e-3/checkpoint-2; do
  python evaluate.py --model $d --base $M --test_prompts $W/data/gsm8k_test_prompts.jsonl --n_gsm8k 8 --n_kl 6 --max_tokens 24 --skip bench --cache $W/cache --out $d/metrics.json
done
mkdir -p $W/runs/base; python evaluate.py --model $M --base $M --test_prompts $W/data/gsm8k_test_prompts.jsonl --n_gsm8k 8 --n_kl 6 --skip bench,kl --max_tokens 24 --out $W/runs/base/metrics.json
# bench needs HF datasets (unavailable here): insert fake prior scores to exercise analyze.py
python - <<EOF
import json,glob,random
for p in glob.glob("$W/runs/**/metrics.json",recursive=True):
    m=json.load(open(p)); m.setdefault("kl_fwd",0.0); m["bench"]={"fake":0.5-0.01*m["kl_fwd"]+random.random()*0.01}; m["prior_avg"]=m["bench"]["fake"]; json.dump(m,open(p,"w"))
EOF
echo "== analyze"; python analyze.py --runs $W/runs --base_metrics $W/runs/base/metrics.json --out $W/figs
echo "SMOKE TEST PASSED"
