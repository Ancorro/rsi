import sys
from pathlib import Path

from wsp import generate, gsm8k

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_gsm8k  # noqa: E402


def test_sample_loads():
    rows = gsm8k.load()
    assert len(rows) == 50
    assert {"id", "question", "gold"} <= rows[0].keys()


def test_extract_boxed():
    assert gsm8k.extract_answer("so the total is \\boxed{1,250}.") == "1250"
    assert gsm8k.extract_answer("<think>maybe 3</think> The answer is \\boxed{$18}") == "18"


def test_extract_last_number_after_think():
    assert gsm8k.extract_answer("<think>7 or 9</think>She earns 18 dollars.") == "18"
    assert gsm8k.extract_answer("answer: 4.00") == "4"


def test_unfinished_think_has_no_answer():
    assert gsm8k.extract_answer("<think>18 18 18 18 18") is None


def test_is_correct():
    assert gsm8k.is_correct("\\boxed{70000}", "70000")
    assert not gsm8k.is_correct("\\boxed{7000}", "70000")
    assert not gsm8k.is_correct("no number here", "5")


def test_prompt_has_literal_boxed():
    assert "\x08" not in generate.PROMPT
    assert r"\boxed{}" in generate.PROMPT.format(question="What is 2+2?")


def test_extract_boxed_requires_backslash_and_handles_nested_braces():
    assert gsm8k.extract_answer("boxed{18} and 5") == "5"
    assert gsm8k.extract_answer(r"\boxed{\text{18}} and 5") == "18"
    assert gsm8k.extract_answer(r"\boxed{\mathbf{1,250}}") == "1250"


def test_in_think_and_prompt_detection():
    assert gsm8k.extract_answer("maybe 18", in_think=True) is None
    assert not gsm8k.is_correct("18", "18", in_think=True)
    assert gsm8k.extract_answer("maybe 3</think>\\boxed{18}", in_think=True) == "18"
    assert gsm8k.extract_answer("done</think><think>unfinished 99") is None
    assert eval_gsm8k._prompt_in_think("<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\n", "Q")
    assert not eval_gsm8k._prompt_in_think("<|im_start|>assistant\n<think>\n\n</think>\n\n", "Q")
