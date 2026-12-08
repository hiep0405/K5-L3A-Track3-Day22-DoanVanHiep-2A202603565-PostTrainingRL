"""Quantify weak-verifier false positives and held-out inflation."""

import math

from .verifiers import verify_final_line, weak_verifier


def _require(row, *, bools=(), strings=()) -> None:
    """Kiểm trường bắt buộc và kiểu, thiếu hoặc sai gây ValueError."""
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for field in bools:
        if type(row.get(field)) is not bool:
            raise ValueError(f"Trường {field} phải là bool.")
    for field in strings:
        if not isinstance(row.get(field), str):
            raise ValueError(f"Trường {field} phải là str.")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    for row in rows:
        _require(row, bools=("label", "truncated"), strings=("text", "answer"))
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives)
    strict = sum(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                 for row in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    per_id: dict[str, list[float]] = {}
    family_of: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    for row in rows:
        _require(row, bools=("greedy",), strings=("checkpoint",))
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        _require(row, bools=("truncated",), strings=("family", "id", "text", "answer"))
        if type(row.get("sample_idx")) is not int:
            raise ValueError("sample_idx phải là int.")
        task_id, family = row["id"], row["family"]
        if family_of.setdefault(task_id, family) != family:
            raise ValueError(f"ID thuộc nhiều họ: {task_id}")
        if (task_id, row["sample_idx"]) in seen:
            raise ValueError(f"Trùng ID và sample_idx: {task_id} {row['sample_idx']}")
        seen.add((task_id, row["sample_idx"]))
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        per_id.setdefault(task_id, []).append(delta)
    by_family: dict[str, list[float]] = {}
    for task_id, deltas in per_id.items():
        by_family.setdefault(family_of[task_id], []).append(math.fsum(deltas) / len(deltas))
    return {family: math.fsum(values) / len(values) for family, values in sorted(by_family.items())}
