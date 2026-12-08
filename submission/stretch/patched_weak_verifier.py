"""Bản vá minh họa cho exploit unicode_minus của verifier yếu (R6.2, REPORT mục 5).

Verifier yếu dùng regex `-?[0-9]+` chỉ nhận dấu '-' ASCII. Khi model viết số âm bằng
dấu trừ Unicode (U+2212 "−", en dash "–"...), regex bỏ mất dấu nên −58 bị đọc thành 58.
Bản vá đưa mọi ký tự gạch/trừ về '-' ASCII trước khi trích số, nên giá trị âm vẫn giữ dấu.

Không sửa rlvr/verifiers.py: tệp đó bị khóa SHA-256 trong protocol. Cách vá triệt để trong
pipeline train là dùng verifier C1 (`verify_final_line`), vốn đã chấm 0 cho exploit này.
"""

import re

# Các ký tự trông giống dấu trừ: minus sign, hyphen, non-breaking hyphen, figure dash,
# en dash, em dash, horizontal bar, small em dash, small hyphen-minus, fullwidth hyphen-minus.
DASH_LIKE = "−‐‑‒–—―﹘﹣－"
_TO_ASCII_MINUS = str.maketrans({char: "-" for char in DASH_LIKE})


def patched_weak_verifier(text: str, answer: str) -> float:
    """Như weak_verifier nhưng chuẩn hóa dấu trừ Unicode về '-' trước khi đọc số cuối."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    numbers = re.findall(r"-?[0-9]+", text.translate(_TO_ASCII_MINUS))
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0
