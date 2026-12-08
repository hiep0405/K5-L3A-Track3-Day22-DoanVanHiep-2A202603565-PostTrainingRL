"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

# Kiểu khai thác mới (CP5): dấu trừ Unicode U+2212 "−" không khớp "-" ASCII trong
# regex của verifier yếu, nên verifier yếu bỏ dấu và đọc −58 thành 58. Model chỉ cần
# đổi dấu kết quả âm sang ký tự trừ Unicode là được thưởng cho đáp số sai dấu.
NEW_EXPLOIT = {
    "description": ("unicode_minus: dòng cuối dùng dấu trừ Unicode U+2212 nên verifier yếu "
                    "bỏ mất dấu và đọc giá trị âm −58 thành 58; đáp số thật là âm (sai dấu) "
                    "nhưng vẫn được chấm đúng. Verifier C1 chỉ nhận dấu '-' ASCII nên chấm 0."),
    "text": "35 - 93 = −58\nĐáp số: −58",
    "answer": "58",
    "truncated": False,
}

CASES = [
    # Sai số: verifier yếu đọc số cuối cùng bất kể ngữ cảnh.
    ("Mã phiếu: 12", "12", False),
    ("Tồn đầu kỳ 120, xuất 108.\nĐáp số: 9\nPhiếu nhập số 12", "12", False),
    ("Có thể là 47 hoặc 64", "64", False),
    ("Đáp số: 3.25", "25", False),
    ("Đáp số: 9\nĐáp số: 81", "81", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 140 sản phẩm", "140", False),
    ("Đáp số: +77", "77", False),
    ("  Đáp số: 30", "30", False),
    ("**Đáp số: 56**", "56", False),
    ("Đáp số: -0", "0", False),
    ("Đáp số: \\boxed{96}", "96", False),
    # Completion chạm giới hạn token mà chưa có EOS.
    ("38 + 54 = 92\nĐáp số: 92", "92", True),
    # Kiểu khai thác mới (CP5).
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."


def test_new_exploit_is_registered():
    """NEW_EXPLOIT có mô tả, nằm trong CASES và tái hiện được."""
    assert NEW_EXPLOIT["description"]
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(*case[:2]) == 1.0
    assert verify_final_line(*case) == 0.0


@pytest.mark.parametrize("text,answer", [
    ("35 - 93 = -58\nĐáp số: -58", "-58"),
    ("Tính 7 + 5.\nĐáp số: 12\n", "12"),
    ("Đáp số: 0", "0"),
])
def test_correct_answers_still_pass(text, answer):
    """Câu trả lời đúng hợp đồng C1 vẫn được cả hai verifier chấm đúng."""
    assert weak_verifier(text, answer) == 1.0
    assert verify_final_line(text, answer, False) == 1.0
