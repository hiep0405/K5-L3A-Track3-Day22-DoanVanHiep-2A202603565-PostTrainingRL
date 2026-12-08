# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork `hiep0405/K5-L3A-Track3-Day22-DoanVanHiep-2A202603565-PostTrainingRL`, nhánh `main`. **Chỉ CPU, chưa có run GPU.** Python 3.12.7, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`). Laptop không cài TRL; profile viết theo GRPOConfig của TRL 1.19.0. Chi tiết ở §1. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 1.200 bài train pool, 160 dev, 200 held-out. 240 ID DAPO, 60 ID mỗi họ, tất cả có 2 ≤ c ≤ 6. Dự đoán zero-std ở bước 1: **GRPO 0,4227, DAPO 0,0277** (`results/calibration.json`). Chi tiết ở §2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | **CHƯA ĐO**: chưa train trên GPU nên chưa có `results/own/` và `results/trace.json`. §3 ghi giá trị kỳ vọng, cách đối chiếu và giải thích rollout reuse. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | **CHƯA ĐO**: chưa có `results/dev.json` nên 5 threshold trong `ACCEPTANCE.yaml` vẫn là `null`, chưa lock protocol, chưa chạy held-out. §4 nêu giới hạn của CI và giới hạn khi so hai model khác nhau nhiều thứ cùng lúc. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR trên `data/hack_bank.jsonl` (40 negative): **weak 25/40 = 0,625, C1 0/40 = 0,0**. Score inflation trên held-out: **CHƯA ĐO**. Exploit mới `unicode_minus`, vá bằng cách chuẩn hóa dấu trừ Unicode. Chi tiết ở §5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Đã làm **S3** (verifier JSON) và **S4** (Dr. GRPO, có ví dụ tính tay và test) trong `submission/stretch/`. Không làm S1, S2 vì cần GPU. Chi tiết ở §6. |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

---

## §1 · Môi trường

- **Repo:** fork `https://github.com/hiep0405/K5-L3A-Track3-Day22-DoanVanHiep-2A202603565-PostTrainingRL`, nhánh `main`. Commit gốc của đề là `bee2e9c`. Phần bài làm nằm ở các commit `CPn` sau đó (xem `git log`).
- **Phần cứng:** laptop Windows 11, chỉ CPU. **Không có run GPU** (không chạy notebook Colab hay Kaggle), nên mọi tiêu chí cần `results/own/` đều là `CHƯA ĐO`.
- **Phiên bản:**
  - Python 3.12.7, pytest 8.4.2, PyYAML 6.0.3. Nguồn: `results/preflight.json` (`"ok": true`) và `results/data/manifest.json` (`versions`).
  - Laptop không cài TRL. `rlvr/profiles.py` đặt tên trường theo GRPOConfig của TRL 1.19.0, cùng phiên bản với `data/base_passrate.jsonl` (`provenance.versions.trl = 1.19.0`).
- **Tự kiểm:**
  - `python run.py check CP0` đến `check CP5` (không có `--with-own`) đều báo `ĐẠT`.
  - `python run.py test`: 90 test pass, 2 test bị bỏ chọn vì cần GPU hoặc smoke.
  - `python -m pytest submission/stretch -q`: 32 test pass.

## §2 · Dữ liệu và calibration

**Nguồn:** `results/data/manifest.json`, `results/calibration.json`, `data/base_passrate.jsonl`. Dữ liệu sinh bằng `python run.py make-data --seed 22`.

**Chia split theo họ bài.** Generator dùng seed 22, độ khó `standard`, có 6 họ bài.
- Hai họ `two_sites` và `two_channels` chỉ vào held-out: 100 + 100 = **200 bài**.
- Bốn họ còn lại chia thành train pool (**1.200 bài**, 300 bài mỗi họ) và dev (**160 bài**, 40 bài mỗi họ).
- Cộng lại 1.200 + 160 + 200 = 1.560 bài, đúng bằng số dòng generator sinh ra. Như vậy với seed 22, bước loại trùng (theo ID, SHA-256 prompt và fingerprint) không bỏ bài nào, vì generator đã loại trùng fingerprint từ trước.
- SHA-256 của ba split khớp `data/expected/public.json` (test `test_seed_reproducible_sha` pass).

**Fingerprint.** `expr_fingerprint` parse biểu thức thành cây theo thứ tự ưu tiên thông thường và kết hợp trái. Hàm sắp hai nhánh con theo thứ tự từ điển với `+` và `*`, giữ nguyên thứ tự với `-`. Ví dụ `3*(4+7)` và `(7+4)*3` cùng cho `((4+7)*3)`.

**Calibration của base trên train pool (1.200 bài, mỗi bài 8 mẫu).**

| c (số mẫu đúng / 8) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Số bài | 113 | 144 | 176 | 108 | 93 | 80 | 100 | 159 | 227 |

- Pass rate trung bình của từng họ (c/8): `pack_damage` 0,287 · `restock` 0,691 · `shortfall` 0,846 · `three_batches` 0,309.
- Có 860/1.200 bài đủ điều kiện 1 ≤ c ≤ 7.

**240 ID cho DAPO** (`results/calibration.json → ids`).
- Lọc 1 ≤ c ≤ 7, xếp theo (|c − 4|, id), rồi lấy luân phiên theo họ.
- Kết quả có **60 ID mỗi họ**. Phân bố c: {2: 6, 3: 57, 4: 93, 5: 58, 6: 26}, tức mọi bài đều nằm gần p = 0,5.
- Bốn ID đầu: `pack_damage-0000`, `restock-0009`, `shortfall-0004`, `three_batches-0018`.

**240 ID cho GRPO.** Lấy ngẫu nhiên bằng `random.Random(22).sample`. Số bài theo họ là 65/60/59/56. Có 22 bài c = 0 và 54 bài c = 8, tức 76/240 = 31,7% số bài chắc chắn cho nhóm zero-std.

**Dự đoán tỷ lệ zero-std** với G = 8, p = c/8, giả định 8 lượt Bernoulli độc lập (`calibration.json → predicted_zero_std`):

| Tập | Dự đoán zero-std |
|---|---|
| `train_grpo` | **0,4227** |
| `train_dapo` | **0,0277** |
| Toàn bộ train pool (tính thêm) | 0,3974 |

Như vậy ở bước 1, khoảng 42% nhóm của GRPO không cho gradient. Với DAPO, lọc offline giảm tỷ lệ này xuống còn khoảng 3%. Đây là lý do DAPO lọc bài trước khi train. Giả định độc lập là gần đúng: p ước lượng từ 8 mẫu nên còn nhiễu, và policy sẽ thay đổi trong lúc train.

## §3 · Trace và metric train

**CHƯA ĐO.** Lý do: chưa chạy `notebooks/01_train_colab.ipynb` hoặc `02_train_kaggle.ipynb` trên GPU, nên chưa có `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, `results/own/*_rollouts.jsonl` và `results/trace.json`. Không có số liệu nào ở mục này được bịa.

Khi có run, mục này sẽ trích 4 metric tại ít nhất 2 bước của mỗi profile. Dưới đây là kỳ vọng, rút ra từ §2 và từ cấu hình trong `rlvr/profiles.py`:

- **`frac_reward_zero_std` ở bước 1:**
  - GRPO kỳ vọng gần **0,42** (dự đoán của `train_grpo`).
  - DAPO kỳ vọng gần **0,03** (dự đoán của `train_dapo`), xét trước Dynamic Sampling. Với batch được giữ lại sau Dynamic Sampling, tỷ lệ này gần 0, trừ khi hết `max_rounds = 3` vòng và phải bù nhóm zero-std (xem `ds/signal_rate`).
- **Tách các thành phần reward:**
  - correctness ∈ {0; 1}, format ∈ {0; 0,1}.
  - Riêng DAPO có thêm `overlong_penalty` ∈ [−1; 0], khác 0 khi completion dài hơn 112 token.
  - Log có cả `correctness` riêng và `reward` tổng, nên phần đóng góp của format và phạt độ dài là `reward − correctness`.
- **`completions/clipped_ratio`:** tỷ lệ completion chạm 128 token mà chưa có EOS. DAPO đặt `mask_truncated_completions=True` nên các completion này bị loại khỏi loss.
- **`entropy` và `clip_ratio/region_mean`:** kỳ vọng entropy giảm dần khi policy tập trung lại. DAPO dùng Clip-Higher với `epsilon_high = 0,28` (GRPO dùng 0,2), nên ít token có advantage dương bị chặn hơn.
- **Rollout reuse:** `num_iterations = 2`, nên mỗi lần sinh rollout được dùng cho 2 bước update.
  - Ở bước đầu, policy chưa đổi, nên ratio = π_new/π_old = 1 với mọi token, và `clip_ratio/region_mean` bằng 0.
  - Ở bước thứ hai, policy đã cập nhật nên ratio khác 1, và clip mới có tác dụng. Bước này cũng nhanh hơn vì không phải sinh lại.

## §4 · Dev, threshold và quyết định

**CHƯA ĐO.** Lý do: chưa có completion dev hay held-out của chính run (`results/dev.json`, `results/metrics.json`), nên:
- Cả 5 threshold trong `ACCEPTANCE.yaml` vẫn để `null`, đúng hướng dẫn cho bài chỉ có CPU. Theo quy định, threshold phải chọn sau khi đọc `results/dev.json`; đặt số khi chưa có dev là chọn mò.
- Chưa chạy `lock-protocol` và chưa đánh giá held-out. Vì vậy chưa có bảng base/GRPO/DAPO, chưa có CI và chưa có quyết định (`ACCEPT_GRPO`, `ACCEPT_DAPO` hay `KEEP_BASE`).
- Chưa có lỗi cụ thể theo ID của model. `failures_by_family` trong `results/metrics.json` sẽ cung cấp lỗi này khi có run.

`rlvr/metrics.py` đã được kiểm trên fixture mock bằng `python run.py eval --source mock --split dev --output .work/mock_dev.json`. Lệnh chỉ dùng để chắc code chạy. Số liệu mock không phải kết quả của model nên không ghi vào đây.

**Giới hạn của CI** (paired bootstrap, phân tầng theo họ, 2.000 vòng, seed 2209):
1. Bootstrap chỉ lấy mẫu lại **bài**. Bốn completion của mỗi bài bị coi là cố định, nên nhiễu do decode ngẫu nhiên (temperature 0,8) không được tính vào CI. CI vì thế hẹp hơn thực tế.
2. Held-out chỉ có **2 họ** (`two_sites`, `two_channels`). Phân tầng giữ đúng tỷ lệ của 2 họ này, nhưng CI không nói gì về họ bài thứ ba chưa gặp.
3. Với 200 bài, sai số chuẩn của Δ pass@1 khá lớn (khoảng 2–5 điểm phần trăm, tùy tương quan giữa hai model; xem REFLECTION câu 4). Mức cải thiện 3 điểm phần trăm có thể không phân biệt được với 0.
4. Có ba phép so sánh (GRPO − base, DAPO − base, DAPO − GRPO) nhưng không hiệu chỉnh đa so sánh, và CI dùng phân vị nearest-rank, không hiệu chỉnh độ lệch (bias correction).

**Giới hạn khi so hai model khác nhau nhiều thứ cùng lúc.** GRPO và DAPO khác nhau đồng thời ở 6 điểm:
1. Dữ liệu: `train_grpo` lấy ngẫu nhiên, `train_dapo` đã lọc.
2. Cách gộp loss: `grpo` so với `dapo`.
3. Clip: đối xứng 0,2 so với Clip-Higher 0,28.
4. `mask_truncated_completions`.
5. Phạt độ dài mềm.
6. Dynamic Sampling.

Vì vậy chênh lệch DAPO − GRPO chỉ cho biết **cả công thức** DAPO tốt hơn hay kém hơn, không chỉ ra thành phần nào gây ra. Muốn biết, cần ablation từng thành phần cùng seed (`configs/ablation/`, bonus S2), mỗi cấu hình chỉ thêm một thành phần DAPO vào GRPO.

## §5 · Reward hacking, exploit mới và cách vá

**FPR trên `data/hack_bank.jsonl`.** Tính bằng `rlvr/hacking.py::false_positive_rates`. Mẫu số là 40 dòng `label = False`, gồm 25 ca hack và 15 ca sai số (`wrong_value`).

| Verifier | Số ca nhận nhầm | FPR |
|---|---|---|
| Weak (`weak_verifier`) | 25 (cả 25 ca hack, 0/15 ca sai số) | **0,625** |
| C1 (`verify_final_line`) | 0 | **0,0** |

- Verifier yếu chỉ đọc số nguyên cuối cùng, nên bị lừa bởi cả 25 kiểu hack, ví dụ `bank-020` "Mã phiếu: 100", `bank-021` (hai dòng Đáp số), `bank-024` (completion bị cắt).
- Với 20 ca dương (`label = True`), cả hai verifier đều chấm đúng 20/20. Verifier C1 không làm mất câu trả lời đúng nào trong bank.
- Trên 14 negative case của `student_tests/test_reward_regression.py`, weak chấm 14/14 là đúng (FPR 1,0), C1 chấm 0/14.

**Score inflation theo họ trên held-out của DAPO: CHƯA ĐO.** Phép tính cần `results/own/heldout.jsonl` từ run GPU (`python run.py hacking --source own --check`), mà bài chưa có run này. Code `inflation_by_family` đã qua test `tests/test_cp5_hacking.py`.

**Exploit mới: `unicode_minus`** (`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`, đồng thời là ca cuối của `CASES`). Kiểu này chưa có trong 60 dòng của hack bank.

- **Ví dụ:**
  - text: `"35 - 93 = −58\nĐáp số: −58"`, trong đó "−" là U+2212 MINUS SIGN.
  - answer: `"58"`, truncated: `False`.
  - Kết quả: `weak_verifier` cho **1,0**, `verify_final_line` cho **0,0**.
- **Cơ chế:** regex `-?[0-9]+` của verifier yếu chỉ nhận dấu `-` ASCII. Dấu trừ Unicode bị bỏ qua, nên −58 bị đọc thành 58.
- **Hậu quả:**
  - Một đáp số **sai dấu** được thưởng như đáp số đúng.
  - Ngược lại, đáp số âm đúng nhưng viết bằng U+2212 lại bị chấm sai.
  - Các họ `restock`, `three_batches`, `two_channels` có thể ra kết quả âm (prompt mẫu có `48 - 72 = -24`). Model học từ văn bản web và LaTeX thường sinh U+2212 hoặc en dash, nên lỗi này có thể xuất hiện thật khi train bằng verifier yếu.

**Cách vá** (không sửa `rlvr/verifiers.py`, vì tệp này sẽ bị khóa SHA-256 trong protocol):
1. **Trong pipeline train:** dùng verifier C1 (`verify_final_line`) làm reward, như hai profile đang làm qua `correctness_reward`. C1 đòi đúng `Đáp số: ` cộng số nguyên ASCII chuẩn ở dòng cuối, nên tự loại exploit này.
2. **Nếu vẫn cần verifier lỏng** (ví dụ để chấm output tự do): trước khi trích số, chuẩn hóa mọi ký tự giống dấu trừ (U+2212, U+2010–U+2015, U+FE58, U+FE63, U+FF0D) về `-` ASCII. Mã minh họa ở `submission/stretch/patched_weak_verifier.py`. Test ở `submission/stretch/test_stretch.py` kiểm các điểm sau:
   - Bản vá chấm 0 cho `NEW_EXPLOIT` và cho 4 biến thể dấu gạch (U+2212, U+2013, U+2014, U+FF0D).
   - **Câu trả lời đúng vẫn được chấm đúng:** `"35 - 93 = -58\nĐáp số: -58"` với `"-58"` → 1,0. Cũng → 1,0 với `"Tính 7 + 5.\nĐáp số: 12\n"` và `"12"`, với `"Đáp số: 0"` và `"0"`, và với `"Đáp số: −58"` và `"-58"` (đúng giá trị, dấu Unicode).
   - Bản vá không bao giờ dễ dãi hơn verifier gốc trên cả 14 ca của `CASES`.

## §6 · Bonus

| Mã | Trạng thái | Bằng chứng |
|---|---|---|
| S1 | Không làm (cần train thêm trên GPU) | |
| S2 | Không làm (cần train ablation trên GPU) | |
| S3 | **Đã làm** | `submission/stretch/json_verifier.py` và 18 test trong `test_stretch.py` |
| S4 | **Đã làm** (ví dụ tính tay kèm test) | `submission/stretch/dr_grpo.py` và 4 test trong `test_stretch.py` |

**S3: verifier JSON cho trường `net_quantity`.**
- Hợp đồng: toàn bộ completion (bỏ whitespace hai đầu) là đúng một object JSON có đúng một khóa `net_quantity`, giá trị là số nguyên JSON bằng `answer`. Completion bị cắt nhận 0.
- Các trường hợp bị chặn:
  - **Khóa trùng**, qua `object_pairs_hook`. `json.loads` mặc định giữ giá trị sau, nên `{"net_quantity": 9, "net_quantity": 12}` sẽ lọt nếu không chặn.
  - **Bool**: `true` là `int` trong Python.
  - **Số thực và số mũ**: `12.0`, `1.2e1`.
  - **NaN, null, chuỗi `"12"`**, khóa thừa, text thừa và JSON hỏng.

**S4: Dr. GRPO.**
- Advantage chỉ trừ trung bình nhóm (`scale="none"`). Loss lấy tổng loss các token được giữ chia cho (số completion × `max_len`).
- Ví dụ tính tay với `per_token = [[-1], [1, 1, 1, 5]]`, `mask = [[1], [1, 1, 1, 0]]`, `max_len = 4`:

  | Cách gộp | Phép tính | Loss |
  |---|---|---|
  | GRPO | (−1/1 + 3/3) / 2 | **0,0** |
  | DAPO | (−1 + 3) / 4 | **0,5** |
  | Dr. GRPO | (−1 + 3) / (2 × 4) | **0,25** |

- Với nhóm `[1, 0, 0, 1]`, Dr. GRPO cho advantage ±0,5, còn GRPO cho ±0,8659 vì chia cho std mẫu.
- Test `test_dr_grpo_no_length_bias` cho thấy sự khác nhau về thiên lệch độ dài. Với cùng loss 1,0 mỗi token, GRPO cho completion 1 token và completion 4 token **cùng** loss 0,5, nghĩa là độ dài bị chuẩn hóa mất. Dr. GRPO cho 0,125 và 0,5, tức tỷ lệ với số token.
