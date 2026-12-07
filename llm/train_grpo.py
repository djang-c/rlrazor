"""GRPO on GSM8K with a binary correctness reward, no KL penalty (as in the paper), optional reward noise.

  python llm/train_grpo.py --out runs/grpo/lr2e-6 --lr 2e-6
  python llm/train_grpo.py --out runs/noise_grpo_p0.2/lr2e-6 --reward_noise 0.2
  python llm/train_grpo.py --out runs/rft_online/lr2e-6 --one_zero     # 1-0 REINFORCE: on-policy SFT on own correct samples

Dr. GRPO semantics for every run: loss_type="dr_grpo", scale_rewards="none" (no std division), beta=0.
Mixed precision: fp32 master weights + bf16 autocast (PLAN §0.3). vLLM runs colocated on the same GPU.
"""
import argparse, json, os

# TRL's colocate mode initialises a torch.distributed group; give a plain `python` launch a 1-process world.
for k, v in dict(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1").items():
    os.environ.setdefault(k, v)
os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 1000))

import torch
from datasets import Dataset
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer
from common import read_jsonl, make_reward_fn
from trlcompat import build_config, load_causal_lm, save_train_args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", default="data/gsm8k_train_prompts.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--num_generations", type=int, default=8)
    ap.add_argument("--prompts_per_step", type=int, default=32)
    ap.add_argument("--micro_bs", type=int, default=16, help="completions per forward; set by hw_profile.sh")
    ap.add_argument("--num_iterations", type=int, default=1, help="mu: optimisation passes per generation batch")
    ap.add_argument("--beta", type=float, default=0.0, help="KL coefficient (paper: 0)")
    ap.add_argument("--reward_noise", type=float, default=0.0)
    ap.add_argument("--one_zero", action="store_true", help="1-0 REINFORCE: advantage = raw reward, no centering")
    ap.add_argument("--max_completion", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--use_vllm", type=int, default=-1, help="-1 auto (cuda+vllm installed)")
    ap.add_argument("--vllm_mem", type=float, default=0.3, help="fraction of TOTAL VRAM for colocated vLLM")
    ap.add_argument("--vllm_sleep", type=int, default=0, help="offload vLLM during optimizer phase (16 GB cards)")
    ap.add_argument("--save_every", type=int, default=0)
    ap.add_argument("--n_task", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = read_jsonl(a.prompts)
    if a.n_task:
        rows = rows[:a.n_task]
    ds = Dataset.from_list([{"prompt": r["prompt"], "gold": r["gold"]} for r in rows])
    cuda = torch.cuda.is_available()
    use_vllm = a.use_vllm if a.use_vllm >= 0 else int(cuda and _has_vllm())
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    gen_bs = a.prompts_per_step * a.num_generations
    assert gen_bs % a.micro_bs == 0, "prompts_per_step*num_generations must be a multiple of --micro_bs"
    ga = gen_bs // a.micro_bs
    kw = dict(
        output_dir=a.out, learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.micro_bs, gradient_accumulation_steps=ga,
        num_generations=a.num_generations, max_completion_length=a.max_completion, temperature=a.temperature,
        top_p=1.0, beta=a.beta, num_iterations=a.num_iterations, loss_type="dr_grpo", scale_rewards="none",
        lr_scheduler_type="constant_with_warmup", warmup_steps=10, max_grad_norm=1.0, weight_decay=0.0,
        optim="adamw_torch_fused" if cuda else "adamw_torch",
        bf16=cuda, logging_steps=5, report_to="none", seed=a.seed, data_seed=a.seed,
        save_strategy="steps" if a.save_every else "no", save_steps=a.save_every or 500, save_only_model=True,
        gradient_checkpointing=cuda, gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=bool(use_vllm),
    )
    if use_vllm:
        kw.update(vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem, vllm_max_model_length=2048,
                  vllm_enable_sleep_mode=bool(a.vllm_sleep))
    required = ("beta", "loss_type", "scale_rewards", "num_generations") + (("vllm_mode",) if use_vllm else ())
    cfg, dropped = build_config(GRPOConfig, kw, required=required)
    model = load_causal_lm(a.model, torch.float32)  # fp32 master weights; vLLM gets bf16 copies
    trainer_cls = OneZeroGRPOTrainer if a.one_zero else GRPOTrainer
    tr = trainer_cls(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                     reward_funcs=[make_reward_fn(a.reward_noise, seed=a.seed)])
    extra = dict(method="rft_online" if a.one_zero else "grpo", grad_accum=ga, completions_per_step=gen_bs,
                 n_prompts=len(ds), use_vllm_resolved=use_vllm, ignored_config_fields=dropped)
    save_train_args(a.out, a, **extra)
    tr.train()
    tr.save_model(a.out)
    tok.save_pretrained(a.out)
    save_train_args(a.out, a, total_steps=tr.state.global_step, **extra)
    json.dump(tr.state.log_history, open(os.path.join(a.out, "log_history.json"), "w"), indent=1)


def _has_vllm():
    try:
        import vllm  # noqa
        return True
    except Exception:
        return False


class OneZeroGRPOTrainer(GRPOTrainer):
    """GRPO trainer whose advantage is the raw 0/1 reward (no group-mean baseline):
    gradient = sum over own correct samples of grad log pi -> on-policy rejection-sampling SFT (paper's '1-0 Reinforce').
    Relies on TRL internals; tests/test_one_zero.py verifies it on the installed TRL (PLAN Appendix B.3)."""

    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        if getattr(self, "_last_raw_rewards", None) is not None:
            out["advantages"] = self._last_raw_rewards.to(out["advantages"].device, out["advantages"].dtype)
            self._last_raw_rewards = None
        return out

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        r = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        # rewards are gathered across processes; keep this process's slice
        local = r.sum(dim=1)
        n = len(prompts)
        idx = self.accelerator.process_index
        self._last_raw_rewards = local[idx * n:(idx + 1) * n] if local.shape[0] > n else local
        return r


if __name__ == "__main__":
    main()
