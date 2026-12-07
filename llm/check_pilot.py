"""PLAN §6.7 gate on a GRPO pilot run's log_history.json, plus a timing basis for the §14 budget re-estimate.

  python llm/check_pilot.py runs/_pilot/grpo_lr2e-6
Pass: reward rises >= 3 points (first vs last 5 logs), completion length stays in [50, cap), no NaNs.
"""
import json, math, sys

d = sys.argv[1]
logs = [h for h in json.load(open(f"{d}/log_history.json")) if "loss" in h or "reward" in h]
key = lambda h, *ks: next((h[k] for k in ks if k in h), None)
rew = [key(h, "reward", "rewards/gsm8k_reward_noise0.0/mean") for h in logs]
ln = [key(h, "completions/mean_length", "completion_length") for h in logs]
zs = [key(h, "frac_reward_zero_std") for h in logs]
rew = [r for r in rew if r is not None]
ln = [x for x in ln if x is not None]
print("step  reward  mean_len  frac_zero_std")
for h in logs:
    print(f"{h.get('step', '?'):>4}  {key(h, 'reward') or float('nan'):.3f}  "
          f"{key(h, 'completions/mean_length', 'completion_length') or float('nan'):8.1f}  {key(h, 'frac_reward_zero_std') or float('nan'):.2f}")
ok = True
if len(rew) >= 4:
    k = max(1, min(5, len(rew) // 3))
    gain = sum(rew[-k:]) / k - sum(rew[:k]) / k
    print(f"reward gain (last {k} vs first {k} logs): {gain:+.3f}")
    ok &= gain >= 0.03
else:
    print("too few logged steps"); ok = False
if ln:
    print(f"mean length range {min(ln):.0f}-{max(ln):.0f}")
    ok &= min(ln) >= 50 and max(ln) < 500
if any(isinstance(h.get("loss"), float) and math.isnan(h["loss"]) for h in logs):
    print("NaN loss"); ok = False
zs = [z for z in zs if z is not None]
if zs and sum(zs) / len(zs) > 0.7:
    print("WARNING: >70% zero-advantage groups (PLAN §13.5): consider dynamic sampling for ALL GRPO runs")
print("PILOT OK" if ok else "PILOT FAILED")
print("Wall time of this run is in logs/timing.tsv: scale by (150 or 234)/40 per GRPO run for the budget (PLAN §14).")
sys.exit(0 if ok else 1)
