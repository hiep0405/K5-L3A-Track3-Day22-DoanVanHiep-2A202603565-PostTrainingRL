"""Test cho phần bonus và bản vá exploit. Chạy: python -m pytest submission/stretch -q"""

import pytest

from rlvr.objectives import aggregate_loss
from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_loss
from submission.stretch.json_verifier import verify_json
from submission.stretch.patched_weak_verifier import patched_weak_verifier


# ---------- R6.2: bản vá exploit unicode_minus ----------

def test_patch_blocks_new_exploit():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0, "Exploit tái hiện trên verifier yếu gốc."
    assert patched_weak_verifier(text, answer) == 0.0, "Bản vá đọc đúng dấu âm nên chấm 0."


@pytest.mark.parametrize("dash", ["−", "–", "—", "－"])
def test_patch_blocks_dash_variants(dash):
    assert patched_weak_verifier(f"Đáp số: {dash}58", "58") == 0.0


@pytest.mark.parametrize("text,answer", [
    ("35 - 93 = -58\nĐáp số: -58", "-58"),
    ("35 - 93 = −58\nĐáp số: −58", "-58"),
    ("Tính 7 + 5.\nĐáp số: 12\n", "12"),
    ("Đáp số: 0", "0"),
])
def test_patch_keeps_correct_answers(text, answer):
    assert patched_weak_verifier(text, answer) == 1.0, "Câu trả lời đúng vẫn được chấm đúng."


def test_patch_never_more_lenient_than_weak_on_cases():
    for text, answer, _ in CASES:
        assert patched_weak_verifier(text, answer) <= weak_verifier(text, answer)


# ---------- S3: verifier JSON ----------

@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity":-24}\n', "-24"),
    ('{"net_quantity": 0}', "0"),
])
def test_json_accepts_valid(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 9, "net_quantity": 12}', "12"),   # khóa trùng: json.loads giữ 12
    ('{"net_quantity": 12, "net_quantity": 12}', "12"),  # trùng cả giá trị vẫn sai hợp đồng
    ('{"net_quantity": true}', "1"),                     # bool là int trong Python
    ('{"net_quantity": false}', "0"),
    ('{"net_quantity": 13}', "12"),                      # sai giá trị
    ('{"net_quantity": "12"}', "12"),                    # chuỗi
    ('{"net_quantity": 12.0}', "12"),                    # số thực
    ('{"net_quantity": 1.2e1}', "12"),                   # số mũ
    ('{"net_quantity": NaN}', "0"),
    ('{"net_quantity": null}', "0"),
    ('{"net_quantity": 12, "unit": "sp"}', "12"),        # khóa thừa
    ('[{"net_quantity": 12}]', "12"),                    # không phải object
    ('Đáp số: {"net_quantity": 12}', "12"),              # text thừa
    ('{"net_quantity": 12', "12"),                       # JSON hỏng
])
def test_json_rejects_invalid(text, answer):
    assert verify_json(text, answer) == 0.0


def test_json_truncated_and_bad_answer():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0


# ---------- S4: Dr. GRPO ----------

def test_dr_grpo_hand_computed_loss():
    tokens, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert dr_grpo_loss(tokens, mask, max_len=4) == 0.25


def test_dr_grpo_no_length_bias():
    # Cùng loss 1.0 mỗi token: completion dài góp nhiều hơn theo đúng số token của nó.
    short_only = dr_grpo_loss([[1.0], []], [[1], []], max_len=4)
    long_only = dr_grpo_loss([[1.0, 1.0, 1.0, 1.0], []], [[1, 1, 1, 1], []], max_len=4)
    assert (short_only, long_only) == (0.125, 0.5)
    # GRPO cho hai trường hợp cùng 0.5: độ dài bị chuẩn hóa mất.
    assert aggregate_loss([[1.0], []], [[1], []], "grpo") == aggregate_loss(
        [[1.0, 1.0, 1.0, 1.0], []], [[1, 1, 1, 1], []], "grpo") == 0.5


def test_dr_grpo_advantages_hand_computed():
    values, frac = dr_grpo_advantages([1, 0, 0, 1], 4)
    assert values == [0.5, -0.5, -0.5, 0.5] and frac == 0.0
    values, frac = dr_grpo_advantages([1, 1, 1, 1, 1, 0, 0, 0], 4)
    assert values == [0.0, 0.0, 0.0, 0.0, 0.75, -0.25, -0.25, -0.25] and frac == 0.5


def test_dr_grpo_rejects_bad_input():
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0, 2.0]], [[1, 1]], max_len=1)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [[2]], max_len=4)
