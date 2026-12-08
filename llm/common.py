"""Shared helpers: prompts, GSM8K parsing, answer extraction, rewards (with optional noise)."""
import json, math, random, re

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."


def chat_prompt(question):
    """Conversational prompt in TRL's 'prompt' format (list of messages)."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def gsm8k_gold(answer_field):
    """Gold numeric answer from GSM8K '#### 42' field."""
    return normalize_num(answer_field.split("####")[-1])


def gsm8k_solution_to_target(answer_field):
    """Turn a GSM8K human solution into a completion ending with \\boxed{} (calculator annotations removed)."""
    body, ans = answer_field.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nThe final answer is \\boxed{{{normalize_num(ans)}}}."


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def normalize_num(s):
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        v = float(s)
    except ValueError:
        m = _NUM.findall(s)
        if not m:
            return s
        try:
            v = float(m[-1].replace(",", ""))
        except ValueError:
            return s
    if not math.isfinite(v):  # float() accepts "inf"/"nan"/"infinity" and overflows on huge digit strings
        return s
    return str(int(v)) if abs(v - round(v)) < 1e-6 else f"{v:.4f}".rstrip("0")


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
        k += 1
    return None


def extract_answer(text, strict=False):
    b = last_boxed(text)
    if b is not None:
        return normalize_num(b)
    if strict:
        return None
    m = _NUM.findall(text)
    return normalize_num(m[-1]) if m else None


def is_correct(completion_text, gold):
    pred = extract_answer(completion_text)
    return pred is not None and pred == normalize_num(gold)


def completion_text(c):
    """TRL passes completions either as str or as [{'role':'assistant','content':...}]."""
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[0], dict):
        return c[-1].get("content", "")
    return str(c)


def make_reward_fn(noise=0.0, seed=0):
    """Binary correctness reward; w.p. `noise` the reward is flipped (symmetric reward noise)."""
    rng = random.Random(seed)

    def gsm8k_reward(prompts, completions, gold, **kw):
        out = []
        for c, g in zip(completions, gold):
            r = 1.0 if is_correct(completion_text(c), g) else 0.0
            if noise > 0 and rng.random() < noise:
                r = 1.0 - r
            out.append(r)
        return out

    gsm8k_reward.__name__ = f"gsm8k_reward_noise{noise}"
    return gsm8k_reward


def corrupt_answer(gold, rng):
    """A wrong numeric answer near the gold one (used for SFT label noise)."""
    g = float(normalize_num(gold))
    while True:
        delta = rng.choice([-1, 1]) * rng.choice([1, 2, 3, 5, 10, max(1, int(abs(g) * 0.1)), max(2, int(abs(g) * 0.5))])
        w = normalize_num(g + delta)
        if w != normalize_num(gold):
            return w
