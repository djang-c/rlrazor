"""Free disk: delete weight files of checkpoints that already have a row in results/all_metrics.csv (PLAN §0.3, §4.1).
Keeps config.json, metrics.json, train_args.json and per-item eval files. Final run dirs are kept unless --finals
(rft_iterative trains each round from the previous round's final model, so finals stay by default).

A checkpoint's weights are deleted only if BOTH its CSV row and its metrics.json on disk have gsm8k and kl_fwd.

  python llm/prune_ckpts.py --csv results/all_metrics.csv                       # dry run
  python llm/prune_ckpts.py --csv results/all_metrics.csv --yes
  python llm/prune_ckpts.py --csv results/all_metrics.csv --only runs/sft_gold/lr1e-5 --yes
"""
import argparse, csv, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="results/all_metrics.csv")
ap.add_argument("--only", default="", help="restrict to checkpoints under this run directory")
ap.add_argument("--finals", action="store_true", help="also prune final (non checkpoint-N) run dirs")
ap.add_argument("--yes", action="store_true")
a = ap.parse_args()


def recorded(d):
    try:
        m = json.load(open(os.path.join(d, "metrics.json")))
    except Exception:
        return False
    return "gsm8k" in m and "kl_fwd" in m


only = os.path.normpath(a.only) if a.only else ""
done = {os.path.normpath(r["path"]) for r in csv.DictReader(open(a.csv)) if r.get("gsm8k") and r.get("kl_fwd")}
freed, n = 0, 0
for d in sorted(done):
    if only and not (d == only or d.startswith(only + os.sep)):
        continue
    is_ckpt = os.path.basename(d).startswith("checkpoint-")
    if not (is_ckpt or a.finals) or d.endswith("base") or not recorded(d):
        continue
    for f in glob.glob(f"{d}/model*.safetensors") + glob.glob(f"{d}/pytorch_model*.bin"):
        freed += os.path.getsize(f)
        n += 1
        print(("rm " if a.yes else "would rm ") + f)
        if a.yes:
            os.remove(f)
print(f"{'freed' if a.yes else 'would free'} {freed / 2**30:.1f} GiB ({n} files)")
