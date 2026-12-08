"""Bonus S3: verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng: sau khi bỏ whitespace hai đầu, toàn bộ completion là MỘT object JSON có đúng một
khóa "net_quantity", giá trị là số nguyên JSON (không phải bool, float, chuỗi hay null) và
bằng answer (chuỗi số nguyên chuẩn C0). Bị cắt (truncated=True) luôn nhận 0.

Các lỗ hổng mà `json.loads` mặc định để lọt và verifier này chặn:
  - khóa trùng: {"net_quantity": 9, "net_quantity": 12} -> json.loads giữ giá trị SAU (12);
  - bool: true là int trong Python (True == 1);
  - số thực / số mũ: 12.0, 1.2e1 bằng 12 về giá trị nhưng sai kiểu;
  - NaN, Infinity: json.loads nhận mặc định;
  - chuỗi số "12", khóa thừa, text thừa trước/sau object.
"""

import json
import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")


class _Reject(ValueError):
    """Đầu vào JSON vi phạm hợp đồng."""


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("Khóa JSON bị trùng.")
    return dict(pairs)


def _no_constant(name):
    raise _Reject(f"Không nhận hằng {name}.")


def _no_float(literal):
    raise _Reject(f"Không nhận số thực {literal}.")


def parse_net_quantity(text: str) -> int | None:
    """Trả giá trị net_quantity hợp lệ hoặc None."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                           parse_constant=_no_constant, parse_float=_no_float)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {"net_quantity"}:
        return None
    quantity = value["net_quantity"]
    if type(quantity) is not int:
        return None
    return quantity


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """1.0 khi JSON đúng hợp đồng và net_quantity bằng answer, ngược lại 0.0."""
    if (not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None
            or type(truncated) is not bool or truncated):
        return 0.0
    quantity = parse_net_quantity(text)
    return 1.0 if quantity is not None and str(quantity) == answer else 0.0
