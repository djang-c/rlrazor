"""Print the environment and verify the API surface this code relies on (PLAN §4.2, §13.12).

  python llm/check_env.py
Exits non-zero if something required is missing. Copy its output into report/DEVIATIONS.md when it changes.
"""
import dataclasses, importlib, sys

ok = True


def ver(mod):
    try:
        return importlib.import_module(mod).__version__
    except Exception as e:
        return f"MISSING ({type(e).__name__})"


for m in ["torch", "transformers", "trl", "vllm", "datasets", "accelerate", "lm_eval"]:
    print(f"{m:14s} {ver(m)}")

import torch
print(f"python         {sys.version.split()[0]}")
print(f"cuda (torch)   {torch.version.cuda}  available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"gpu            {p.name}  {p.total_memory / 2**30:.1f} GiB  sm_{cap[0]}{cap[1]}")
    print(f"torch archs    {torch.cuda.get_arch_list()}")
    if cap >= (12, 0) and not any("120" in a for a in torch.cuda.get_arch_list()):
        print("ERROR: torch build lacks sm_120 kernels (need a CUDA >= 12.8 wheel)"); ok = False
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize(); (x @ x).sum().item()
    print("bf16 matmul    ok; bf16 supported:", torch.cuda.is_bf16_supported())
else:
    print("WARNING: no CUDA device (fine for the CPU smoke test only)")

try:
    from trl import GRPOConfig, SFTConfig
    g = {f.name for f in dataclasses.fields(GRPOConfig)}
    s = {f.name for f in dataclasses.fields(SFTConfig)}
    need_g = ["beta", "loss_type", "scale_rewards", "num_generations", "use_vllm", "vllm_mode",
              "vllm_gpu_memory_utilization", "max_completion_length", "num_iterations"]
    nice_g = ["vllm_enable_sleep_mode", "vllm_max_model_length", "steps_per_generation", "mask_truncated_completions"]
    need_s = ["completion_only_loss", "max_length"]
    for n in need_g:
        if n not in g:
            print(f"ERROR: GRPOConfig lacks required field {n}"); ok = False
    for n in need_s:
        if n not in s:
            print(f"ERROR: SFTConfig lacks required field {n}"); ok = False
    print("GRPOConfig optional fields present:", [n for n in nice_g if n in g])
    st = [f for f in dataclasses.fields(GRPOConfig) if f.name == "scale_rewards"]
    if st:
        print("scale_rewards default:", st[0].default, "(this code always passes 'none' => Dr. GRPO)")
    from trl import GRPOTrainer
    for meth in ["_generate_and_score_completions", "_calculate_rewards"]:
        if not hasattr(GRPOTrainer, meth):
            print(f"ERROR: GRPOTrainer.{meth} missing: --one_zero override must be ported"); ok = False
except Exception as e:
    print("ERROR importing TRL:", e); ok = False

print("OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
