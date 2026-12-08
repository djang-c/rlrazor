"""PLAN §6.1: answer-extraction unit tests + the 7,473-row gold round-trip."""
import os, random
import pytest
from common import (extract_answer, gsm8k_gold, gsm8k_solution_to_target, is_correct, last_boxed, normalize_num,
                    read_jsonl, corrupt_answer, make_reward_fn)

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_boxed_variants():
    assert extract_answer(r"so \boxed{1,234}.") == "1234"
    assert extract_answer(r"\boxed{\$5}") == "5"
    assert extract_answer(r"\boxed{3.50}") == "3.5"
    assert extract_answer(r"\boxed{-7}") == "-7"
    assert extract_answer(r"first \boxed{3} then \boxed{4}") == "4"


def test_nested_braces_returns_inner():
    assert last_boxed(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"


def test_fallback_and_strict():
    assert extract_answer("I think it is 12 apples, so 15 total") == "15"
    assert extract_answer("no number here") is None
    assert extract_answer("answer 15", strict=True) is None


def test_normalize():
    assert normalize_num("18.0") == "18"
    assert normalize_num("1,000") == "1000"
    assert normalize_num("$12.") == "12"
    assert normalize_num("0.25") == "0.25"


def test_gsm8k_gold():
    assert gsm8k_gold("blah <<3*4=12>>12\n#### 72") == "72"
    assert gsm8k_gold("#### 1,234") == "1234"


def test_corrupt_answer_is_wrong():
    rng = random.Random(0)
    for g in ["0", "1", "72", "1234", "3.5"]:
        for _ in range(50):
            assert corrupt_answer(g, rng) != normalize_num(g)


def test_reward_noise_rate():
    rf = make_reward_fn(noise=0.3, seed=0)
    r = rf(None, [r"\boxed{1}"] * 20000, ["1"] * 20000)
    assert abs((1 - sum(r) / len(r)) - 0.3) < 0.015
    assert make_reward_fn()(None, [[{"role": "assistant", "content": r"\boxed{2}"}]], ["2"]) == [1.0]


def test_gold_roundtrip_all_train():
    p = os.path.join(ROOT, "data", "gsm8k_raw_train.jsonl")
    if not os.path.exists(p):
        pytest.skip("run `python llm/make_data.py gsm8k --out data` first")
    rows = read_jsonl(p)
    assert len(rows) == 7473
    bad = [r for r in rows if not is_correct(gsm8k_solution_to_target(r["answer"]), gsm8k_gold(r["answer"]))
           or extract_answer(gsm8k_solution_to_target(r["answer"]), strict=True) != gsm8k_gold(r["answer"])]
    assert not bad, f"{len(bad)} gold targets do not parse back, e.g. {bad[0]['answer'][-80:]!r}"


def test_non_finite_answers_do_not_crash():
    # regression: base-model GSM8K eval crashed on outputs like \boxed{\infty} (float("inf") -> int() overflow)
    for text in ["\\boxed{inf}", "\\boxed{infinity}", "\\boxed{nan}", "the answer is " + "9" * 400]:
        assert not is_correct(text, "42")
    assert normalize_num("1e999") == "1e999"
