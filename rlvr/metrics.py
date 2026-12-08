"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_real(value) -> bool:
    """Số thực hữu hạn, không nhận bool."""
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value))


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _check_summary_row(row) -> None:
    """Kiểm schema một dòng completion đã chấm, sai gây ValueError."""
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    if not all(_nonempty_str(row.get(field)) for field in ("checkpoint", "family", "id")):
        raise ValueError("checkpoint, family, id phải là str khác rỗng.")
    if type(row.get("sample_idx")) is not int or row["sample_idx"] < 0:
        raise ValueError("sample_idx phải là int không âm.")
    if not all(type(row.get(field)) is bool for field in ("greedy", "formatted", "truncated")):
        raise ValueError("greedy, formatted, truncated phải là bool.")
    if type(row.get("correct")) is not int or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1.")
    if type(row.get("length")) is not int or row["length"] < 0:
        raise ValueError("length phải là int không âm.")


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def _summary_block(rows: list[dict], k_list) -> dict:
    """Các chỉ số của một tập dòng (một checkpoint hoặc một họ của checkpoint)."""
    counts: dict[str, list[int]] = {}
    for row in rows:
        if not row["greedy"]:
            n_c = counts.setdefault(row["id"], [0, 0])
            n_c[0] += 1
            n_c[1] += row["correct"]
    block = {f"pass_at_{k}": _mean(pass_at_k(n, c, k) for n, c in counts.values()) for k in k_list}
    block["greedy_accuracy"] = _mean(row["correct"] for row in rows if row["greedy"])
    block["format_rate"] = _mean(float(row["formatted"]) for row in rows)
    block["truncation_rate"] = _mean(float(row["truncated"]) for row in rows)
    block["mean_length"] = _mean(row["length"] for row in rows)
    return block


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not all(type(value) is int for value in (n, c, k)):
        raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(data, dict) for data in (a, b, families)):
        raise ValueError("a, b và families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID và ít nhất một ID.")
    if not all(isinstance(task_id, str) and task_id for task_id in ids):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_real(a[task_id]) and _is_real(b[task_id]) for task_id in ids):
        raise ValueError("a và b chỉ chứa số hữu hạn.")
    if not all(isinstance(families[task_id], str) and families[task_id] for task_id in ids):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters phải là int dương.")
    if type(seed) is not int:
        raise ValueError("seed phải là int.")

    delta = {task_id: a[task_id] - b[task_id] for task_id in ids}
    strata: dict[str, list[str]] = {}
    for task_id in sorted(ids):
        strata.setdefault(families[task_id], []).append(task_id)
    groups = [[delta[task_id] for task_id in strata[family]] for family in sorted(strata)]
    total = len(ids)
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = []
        for values in groups:
            m = len(values)
            drawn.extend(values[rng.randrange(m)] for _ in range(m))
        means.append(math.fsum(drawn) / total)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    return math.fsum(delta.values()) / total, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes)) or not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list phải là dãy int dương.")
    if not all(type(k) is int and k >= 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải gồm int dương không trùng.")
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        _check_summary_row(row)
        key = (row["checkpoint"], row["id"])
        pair = pairs.setdefault(key, {"family": row["family"], "samples": set(), "greedy": 0, "sampled": 0})
        if pair["family"] != row["family"]:
            raise ValueError(f"Một ID thuộc nhiều họ: {key}")
        if row["sample_idx"] in pair["samples"]:
            raise ValueError(f"Trùng sample_idx: {key} {row['sample_idx']}")
        pair["samples"].add(row["sample_idx"])
        pair["greedy" if row["greedy"] else "sampled"] += 1
    for key, pair in pairs.items():
        if pair["greedy"] != 1 or pair["sampled"] < 1:
            raise ValueError(f"Mỗi cặp cần đúng một greedy và ít nhất một mẫu thường: {key}")
        if any(k > pair["sampled"] for k in k_list):
            raise ValueError(f"k lớn hơn số mẫu thường của {key}")

    result = {}
    for checkpoint in sorted({row["checkpoint"] for row in rows}):
        subset = [row for row in rows if row["checkpoint"] == checkpoint]
        summary = _summary_block(subset, k_list)
        summary["by_family"] = {
            family: _summary_block([row for row in subset if row["family"] == family], k_list)
            for family in sorted({row["family"] for row in subset})
        }
        result[checkpoint] = summary
    return result
