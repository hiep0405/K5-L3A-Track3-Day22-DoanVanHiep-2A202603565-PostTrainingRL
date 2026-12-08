"""Bonus S4: biến thể objective Dr. GRPO ("GRPO Done Right"), tính tay trên ví dụ nhỏ.

Hai thay đổi so với GRPO trong rlvr/objectives.py:
  1. Advantage chỉ trừ trung bình nhóm, KHÔNG chia std (scale="none"): tránh việc nhóm có
     std nhỏ (gần toàn đúng hoặc toàn sai) bị khuếch đại advantage.
  2. Gộp loss: tổng loss của các token được giữ chia cho hằng số
     (số completion x max_completion_length), thay vì chia cho độ dài từng completion
     (GRPO) hay tổng số token được giữ (DAPO). Mẫu số không phụ thuộc độ dài nên không có
     thiên lệch độ dài: một completion sai và dài không bị "pha loãng" phạt.

Ví dụ tính tay (cùng toy với test CP2):
  per_token = [[-1], [1, 1, 1, 5]], mask = [[1], [1, 1, 1, 0]], max_len = 4
  token được giữ: [-1] và [1, 1, 1]; tổng = -1 + 3 = 2
  GRPO    = mean(-1/1, 3/3)      = (−1 + 1) / 2 = 0.0
  DAPO    = 2 / (1 + 3)          = 0.5
  Dr.GRPO = 2 / (2 completion × 4) = 0.25

  Advantage của nhóm [1, 0, 0, 1]: trung bình 0.5
  GRPO (chia std mẫu 0.57735 + 1e-4) = ±0.865875;  Dr. GRPO = ±0.5
"""

import math

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Advantage Dr. GRPO: chỉ trừ trung bình nhóm."""
    return group_advantages(rewards, G, scale="none")


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng loss token được giữ chia cho (số completion x max_len)."""
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    # Tái dùng kiểm tra hình dạng/mask của aggregate_loss.
    aggregate_loss(per_token, mask, "dapo")
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Completion dài hơn max_len.")
    if not per_token:
        return 0.0
    kept = math.fsum(value for row, flags in zip(per_token, mask)
                     for value, flag in zip(row, flags) if flag == 1)
    return kept / (len(per_token) * max_len)
