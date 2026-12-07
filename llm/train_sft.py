"""Supervised fine-tuning on GSM8K (gold / self-generated / teacher / noisy targets), optionally mixed with general data.

  python llm/train_sft.py --data data/sft_gold.jsonl --out runs/sft_gold/lr3e-5 --lr 3e-5
  python llm/train_sft.py --data data/sft_gold.jsonl --general data/general_ext.jsonl --mix 0.2 --out runs/mix_ext_m0.2/lr3e-5
  python llm/train_sft.py --data data/sft_gold.jsonl --prompt_subset data/sft_self_keep1.jsonl ...   # sft_gold_matched

Loss is computed on completion tokens only. Mixed precision: fp32 master weights + bf16 autocast (PLAN §0.3, §13.1).
"""
import argparse, json, os, random
import torch
from datasets import Dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer
from common import read_jsonl
from trlcompat import build_config, load_causal_lm, save_train_args


def _qkey(r):
    return r["prompt"][-1]["content"]


def build_dataset(a):
    task = read_jsonl(a.data)
    if a.prompt_subset:  # keep only prompts that appear in another file (e.g. gold labels on keep1's solved prompts)
        keys = {_qkey(r) for r in read_jsonl(a.prompt_subset)}
        task = [r for r in task if _qkey(r) in keys]
        print(f"prompt_subset: kept {len(task)} task rows whose prompt is in {a.prompt_subset}")
    if a.n_task:
        random.Random(a.seed).shuffle(task)
        task = task[:a.n_task]
    rows = [{"prompt": r["prompt"], "completion": r["completion"]} for r in task]
    n_gen = 0
    if a.general and a.mix > 0:
        gen = read_jsonl(a.general)
        n_gen = int(round(len(rows) * a.mix / (1 - a.mix)))  # mix = fraction of ALL examples that are general
        random.Random(a.seed + 1).shuffle(gen)
        if n_gen > len(gen):
            print(f"WARNING: need {n_gen} general rows but file has {len(gen)}: repeating rows")
            gen = gen * (n_gen // len(gen) + 1)
        rows += [{"prompt": r["prompt"], "completion": r["completion"]} for r in gen[:n_gen]]
        print(f"mixing {n_gen} general examples into {len(task)} task examples (mix={a.mix})")
    random.Random(a.seed + 2).shuffle(rows)
    return Dataset.from_list(rows), len(task), n_gen


def truncation_report(ds, tok, max_len):
    n_trunc, lens = 0, []
    for r in ds:
        text = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False)
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        lens.append(n)
        n_trunc += n > max_len
    lens.sort()
    print(f"seq len: median {lens[len(lens) // 2]}, p99 {lens[int(len(lens) * 0.99)]}, max {lens[-1]}; "
          f"truncated at {max_len}: {n_trunc}/{len(lens)} ({n_trunc / len(lens):.2%})", flush=True)
    return n_trunc / len(lens)


def check_completion_mask(tr):
    """PLAN §8.1: prompt tokens must carry label -100 (or completion_mask 0)."""
    batch = next(iter(tr.get_train_dataloader()))
    ids = batch["input_ids"][0]
    if "completion_mask" in batch:
        m = batch["completion_mask"][0].bool()
    else:
        m = batch["labels"][0] != -100
    m = m & (batch["attention_mask"][0].bool() if "attention_mask" in batch else True)
    first = int(m.float().argmax())
    assert first > 0 and not m[:first].any(), "completion-only loss is NOT active: prompt tokens are trained on"
    tok = tr.processing_class
    print(f"[mask check] trained span starts at token {first}: "
          f"...{tok.decode(ids[max(0, first - 8):first])!r} | {tok.decode(ids[first:first + 12])!r}...", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", required=True)
    ap.add_argument("--prompt_subset", default=None)
    ap.add_argument("--general", default=None)
    ap.add_argument("--mix", type=float, default=0.0)
    ap.add_argument("--n_task", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--bs", type=int, default=32, help="effective batch size (fixed across GPUs)")
    ap.add_argument("--micro_bs", type=int, default=8, help="per-forward batch; set by hw_profile.sh")
    ap.add_argument("--scheduler", default="constant_with_warmup")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--save_every", type=int, default=0, help="also save intermediate checkpoints (for Pareto curves)")
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert a.bs % a.micro_bs == 0, "--bs must be a multiple of --micro_bs"

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cuda = torch.cuda.is_available()
    model = load_causal_lm(a.model, torch.float32)  # fp32 master weights; bf16 only via autocast
    ds, n_task, n_gen = build_dataset(a)
    trunc = truncation_report(ds, tok, a.max_len)
    ga = a.bs // a.micro_bs
    cfg, dropped = build_config(SFTConfig, dict(
        output_dir=a.out, learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.micro_bs, gradient_accumulation_steps=ga,
        lr_scheduler_type=a.scheduler, warmup_steps=a.warmup, weight_decay=0.0, max_grad_norm=1.0,
        optim="adamw_torch_fused" if cuda else "adamw_torch",
        bf16=cuda, logging_steps=10, report_to="none", seed=a.seed, data_seed=a.seed,
        save_strategy="steps" if a.save_every else "no", save_steps=a.save_every or 500, save_only_model=True,
        max_length=a.max_len, completion_only_loss=True,
        gradient_checkpointing=cuda, gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=2 if cuda else 0,
    ), required=("completion_only_loss", "max_length"))
    tr = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    check_completion_mask(tr)
    save_train_args(a.out, a, method="sft", grad_accum=ga, n_task_examples=n_task, n_general_examples=n_gen,
                    n_examples=len(ds), truncation_frac=trunc, ignored_config_fields=dropped)
    tr.train()
    tr.save_model(a.out)
    tok.save_pretrained(a.out)
    save_train_args(a.out, a, method="sft", grad_accum=ga, n_task_examples=n_task, n_general_examples=n_gen,
                    n_examples=len(ds), truncation_frac=trunc, ignored_config_fields=dropped,
                    total_steps=tr.state.global_step)
    json.dump(tr.state.log_history, open(os.path.join(a.out, "log_history.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
