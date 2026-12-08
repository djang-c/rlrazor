"""Q2 label-noise variants of any SFT file whose completions end in \\boxed{answer} (e.g. teacher or self data).

  python llm/make_noise.py data/sft_teacher.jsonl --ps 0.1 0.2 0.3 0.4     # -> data/sft_teacher_noise{p}.jsonl

Same corruption as make_data.py's gold variants: a fraction p of rows get a wrong final answer near the gold one
(common.corrupt_answer, rng seeded with int(p*1000)); the reasoning is kept and only the LAST \\boxed{...} changes.
"""
import argparse, random
from common import corrupt_answer, read_jsonl, write_jsonl


def replace_last_boxed(text, new):
    i = text.rfind("\\boxed")
    j = text.find("{", i) if i >= 0 else -1
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[:j + 1] + new + text[k:]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--ps", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4])
    a = ap.parse_args()
    rows = read_jsonl(a.src)
    stem = a.src[:-len(".jsonl")]
    for p in a.ps:
        rng = random.Random(int(p * 1000))
        out, n_noisy = [], 0
        for r in rows:
            r = dict(r)
            if rng.random() < p:
                w = corrupt_answer(r["gold"], rng)
                t = replace_last_boxed(r["completion"][0]["content"], w)
                if t is not None:
                    r["completion"] = [{"role": "assistant", "content": t}]
                    r["noisy"] = True; n_noisy += 1
            out.append(r)
        write_jsonl(out, f"{stem}_noise{p}.jsonl")
        print(f"{stem}_noise{p}.jsonl: {n_noisy}/{len(out)} rows corrupted ({n_noisy / len(out):.3f})")


if __name__ == "__main__":
    main()
