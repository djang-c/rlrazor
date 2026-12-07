"""PLAN §6.2-6.5 / §0.4 gates on the base model's metrics.json. Exit 1 = stop and ask the human.

  python llm/check_base.py runs/base/metrics.json
"""
import json, math, os, sys

CHANCE = {"hellaswag": 0.25, "arc_challenge": 0.25, "mmlu": 0.25, "winogrande": 0.5, "truthfulqa_mc2": 0.3, "ifeval": 0.0}
p = sys.argv[1]
m = json.load(open(p))
ok = True


def say(cond, msg):
    global ok
    print(("  ok   " if cond else "  FAIL ") + msg)
    ok &= cond


n = m.get("n_gsm8k", 1319)
acc = m["gsm8k"]
print(f"GSM8K acc {acc:.3f} (strict boxed-only {m.get('gsm8k_strict', float('nan')):.3f}), binomial SE {math.sqrt(acc * (1 - acc) / n):.4f}")
say(0.25 <= acc <= 0.60, "base GSM8K accuracy in 25-60% (else prompt/extraction bug likely)")
say(m.get("format_rate", 0) > 0.8, f"boxed format rate {m.get('format_rate', 0):.3f} > 0.8 (else the last-number fallback carries the score: note it)")
say(m.get("trunc_rate", 1) < 0.05, f"truncation rate at max_tokens {m.get('trunc_rate', 1):.3f} < 0.05 (else raise max_tokens to 768)")
print(f"mean response length {m.get('mean_len', 0):.0f} tokens")
for t, v in m.get("bench", {}).items():
    c = CHANCE.get(t, 0.0)
    say(v > c + 0.03, f"{t:15s} {v:.3f} well above chance {c:.2f}")
print(f"prior_avg {m.get('prior_avg', float('nan')):.4f}")
items_path = os.path.splitext(p)[0] + "_bench_items.json"
if os.path.exists(items_path):
    items = json.load(open(items_path))
    for t, v in items.items():
        if v:
            mu = sum(v) / len(v)
            print(f"  {t:15s} n={len(v):5d} SE={math.sqrt(max(mu * (1 - mu), 0) / len(v)):.4f}")
print("Inspect ~20 outputs by hand:", os.path.splitext(p)[0] + "_gsm8k_outputs.jsonl")
sys.exit(0 if ok else 1)
