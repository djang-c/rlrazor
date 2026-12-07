"""PLAN Appendix B.3: the 1-0 REINFORCE override must yield advantages == raw rewards on the installed TRL.
Uses the tiny random model from the smoke test (builds it if missing); runs on CPU, no vLLM."""
import os, subprocess, sys
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
LLM = os.path.join(ROOT, "llm")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    trl = pytest.importorskip("trl")
    d = tmp_path_factory.mktemp("tiny")
    raw = os.path.join(ROOT, "data", "gsm8k_raw_train.jsonl")
    if not os.path.exists(raw):
        subprocess.run([sys.executable, os.path.join(LLM, "make_data.py"), "gsm8k", "--out", str(d)], check=True)
        raw = os.path.join(d, "gsm8k_raw_train.jsonl")
    subprocess.run([sys.executable, os.path.join(LLM, "smoke_test", "make_tiny_model.py"), str(d / "m"), raw], check=True)
    return str(d / "m")


def test_one_zero_advantages(tiny, tmp_path):
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig
    from train_grpo import OneZeroGRPOTrainer
    from trlcompat import build_config
    tok = AutoTokenizer.from_pretrained(tiny)
    model = AutoModelForCausalLM.from_pretrained(tiny)
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": f"q{i}"}], "gold": "1"} for i in range(8)])
    cfg, _ = build_config(GRPOConfig, dict(output_dir=str(tmp_path), num_generations=4, per_device_train_batch_size=4,
                                           max_completion_length=8, scale_rewards="none", loss_type="dr_grpo",
                                           bf16=False, report_to="none", use_cpu=True, use_vllm=False, beta=0.0))

    def rf(prompts, completions, **kw):
        return [float(i % 3 == 0) for i in range(len(completions))]

    tr = OneZeroGRPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, reward_funcs=[rf])
    out = tr._generate_and_score_completions([ds[0]] * 4)
    assert out["advantages"].tolist() == [1.0, 0.0, 0.0, 1.0]
