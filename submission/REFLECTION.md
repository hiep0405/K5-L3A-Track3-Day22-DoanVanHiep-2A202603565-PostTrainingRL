# Phản tư (reflection) Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU. | P(zero-std) = 0,95⁸ + 0,05⁸ ≈ **0,6634** (`zero_std_prob(0.95, 8)`). Gradient của nhóm đó bằng **0**. So với log GPU: **CHƯA ĐO**. Chi tiết ở câu 1 bên dưới. |
| 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng \| đạt C1), và trích kết quả nếu có run GPU. | **CHƯA ĐO** (chưa có `results/dev.json` hay `results/metrics.json`). Câu 2 bên dưới nêu cách tách hai nguồn và công thức tính. |
| 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU. | pass@1 đo độ chính xác trung bình của từng mẫu, pass@4 đo độ phủ. Câu 3 bên dưới có ví dụ số làm đảo thứ hạng. Bảng checkpoint thật: **CHƯA ĐO**. |
| 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm. | CI thật: **CHƯA ĐO**. Với 200 bài, SE của Δ pass@1 khoảng 0,021–0,05, tùy giả định. Muốn thấy 3 điểm phần trăm cần khoảng 800–2.200 bài. Chi tiết ở câu 4 bên dưới. |
| 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì? | Chỉ kết luận được về **cả công thức** DAPO so với GRPO. Phép đối chứng kế tiếp là ablation từng thành phần cùng seed. Chi tiết ở câu 5 bên dưới. |
| 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận? | Báo động khi khoảng cách giữa điểm weak và điểm C1 tăng, FPR của verifier cao, hoặc format rate giảm. Reward train chỉ đo ý kiến của verifier (định luật Goodhart). Chi tiết ở câu 6 bên dưới. |
| 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22. | Chọn theo tín hiệu thu được: có bộ kiểm tự động thì dùng RLVR, có lời giải mẫu thì dùng SFT, có cặp ưu tiên thì dùng DPO. Chi tiết ở câu 7 bên dưới. |
| Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng | Có dùng **Claude Code** (Anthropic). Chi tiết ở mục khai báo AI cuối tệp. |

---

## Câu 1 · Zero-std với p̂ = 0,95, G = 8

**Xác suất.** P(zero-std) = P(cả 8 mẫu đúng) + P(cả 8 mẫu sai):

0,95⁸ + 0,05⁸ = 0,66342043 + 3,9·10⁻¹¹ ≈ **0,6634**

Kết quả này khớp `rlvr.data.zero_std_prob(0.95, 8) = 0.6634204313281248`. Nghĩa là khoảng 2/3 số nhóm của một bài "quá dễ" không dạy được gì.

**Gradient.** Mọi reward trong nhóm bằng nhau, nên advantage Âᵢ = rᵢ − mean(r) = 0 với mọi i (với `scale="group"`, mẫu số là std + eps = 1e-4 > 0, nên advantage vẫn bằng 0). Surrogate của mỗi token là −min(ratio·0, clip·0) = 0. Với beta = 0 thì không có số hạng KL. Vậy **gradient của nhóm bằng 0**: nhóm chỉ tốn công sinh rollout.
- Với GRPO, các token của nhóm này vẫn được tính vào mẫu số khi lấy trung bình theo completion.
- Với DAPO, chúng vẫn được tính vào tổng số token của batch.

Cả hai trường hợp đều làm loãng gradient của các nhóm có tín hiệu. Đây là lý do DAPO lọc offline (`train_dapo`, dự đoán zero-std 0,0277 so với 0,4227 của `train_grpo`, nguồn `results/calibration.json`) và dùng thêm Dynamic Sampling.

**So với log GPU: CHƯA ĐO.** Chưa có `results/own/*_log.jsonl`. Khi có log, cần so `frac_reward_zero_std` ở step 1 với 0,4227 (GRPO) và 0,0277 (DAPO, trước Dynamic Sampling).

## Câu 2 · Format hay correctness?

**CHƯA ĐO.** Chưa có completion dev hoặc held-out của run. Cách tách hai nguồn khi có số liệu:
- `format_rate` và `greedy_accuracy` trong `results/metrics.json → checkpoints.<ckpt>` cho tỷ lệ đạt hợp đồng C1 và tỷ lệ đúng.
- Do `correct = 1` kéo theo `formatted = True` (C1 chấm 0 nếu không parse được), ta có:

  P(đúng) = P(đạt C1) × P(đúng | đạt C1), nên P(đúng | đạt C1) = pass@1 / format rate.

  Hai đại lượng phải tính trên cùng tập mẫu thường (greedy=False). `format_rate` trong `summarize` gộp cả mẫu greedy, nên cần tính lại từ raw completion: lọc mẫu có `parse_final_line(text) is not None` rồi lấy tỷ lệ `verify_final_line` = 1 trên tập đó.

**Cách đọc kết quả:**
- Nếu từ base sang GRPO/DAPO `format_rate` tăng mạnh mà P(đúng | đạt C1) gần như không đổi, điểm tăng chủ yếu nhờ **format**. Model học viết đúng dòng `Đáp số: N` chứ không tính giỏi hơn.
- Nếu P(đúng | đạt C1) tăng, model thực sự tính đúng hơn.

Về reward: format chỉ đóng góp 0,1, còn correctness đóng góp 1,0. Nhưng với base có format_rate thấp, gradient ban đầu vẫn có thể đến chủ yếu từ việc sửa format.

## Câu 3 · Vì sao pass@1 và pass@4 xếp hạng khác nhau

pass@1 đo xác suất **một** mẫu đúng, tức độ chính xác trung bình. pass@4 đo xác suất **ít nhất một trong 4** mẫu đúng, tức độ phủ và độ đa dạng.

Ví dụ số, mỗi bài 4 mẫu, dùng `pass_at_k` trong `rlvr/metrics.py`:

| Model | Phân bố số mẫu đúng | pass@1 | pass@4 |
|---|---|---|---|
| A | Mọi bài có c = 2 | 0,5 | 1,0 |
| B | 60% bài c = 4, 40% bài c = 0 | **0,6** | **0,6** |

Theo pass@1 thì B hơn A, theo pass@4 thì A hơn B.

RL (GRPO/DAPO) thường **mài sắc** phân phối. Entropy giảm, xác suất dồn vào đáp án model đã hay đúng, nên pass@1 tăng. Nhưng với các bài khó, model ít "thử" hướng khác, nên pass@4 có thể không tăng hoặc giảm so với base. Clip-Higher của DAPO được thiết kế để làm chậm việc entropy sụp đổ.

Bảng checkpoint và entropy thật: **CHƯA ĐO**.

## Câu 4 · CI của DAPO − GRPO và cỡ mẫu

CI thật của `dapo_minus_grpo.pass_at_1` trong `results/metrics.json`: **CHƯA ĐO**, nên chưa biết CI có chứa 0 hay không.

**Sai số chuẩn với n = 200 bài**, với dᵢ = pass@1 của DAPO − pass@1 của GRPO trên bài i (ghép cặp theo bài), SE(Δ) = σ_d / √n:

| Giả định | σ_d | SE | Nửa độ rộng CI 95% (1,96·SE) |
|---|---|---|---|
| Không ghép cặp, tệ nhất (p = 0,5) | √(2·0,25) ≈ 0,707 | 0,707/√200 ≈ **0,050** | ≈ 0,098 |
| Ghép cặp, hai model tương quan vừa | 0,5 | **0,035** | ≈ 0,069 |
| Ghép cặp, tương quan cao (pass@1 trung bình trên 4 mẫu nên đã giảm nhiễu) | 0,3 | **0,021** | ≈ 0,042 |

Trong mọi giả định, nửa độ rộng CI đều lớn hơn 3 điểm phần trăm. Với 200 bài, chênh lệch 3 điểm phần trăm nhiều khả năng **không phân biệt được với 0**.

**Cỡ mẫu để thấy Δ = 0,03**, với α = 0,05 hai phía và power 80%:

n ≈ (1,96 + 0,84)² · σ_d² / 0,03² = 7,84 · σ_d² / 0,0009

- Với σ_d = 0,3: n ≈ **784 bài**.
- Với σ_d = 0,5: n ≈ **2.178 bài**.

Các giả định đi kèm:
- Các bài độc lập.
- σ_d ước lượng được từ dev.
- Hiệu ứng đồng đều giữa các họ. Phân tầng theo họ chỉ giảm phương sai khi các họ khác nhau rõ rệt.
- Bỏ qua nhiễu do decode (temperature 0,8). Muốn tính nhiễu này thì phải tăng số mẫu mỗi bài.

## Câu 5 · Nhiều thứ cùng đổi thì kết luận được gì

GRPO và DAPO khác nhau đồng thời ở 6 điểm:
1. Dữ liệu: `train_grpo` ngẫu nhiên, `train_dapo` đã lọc 2 ≤ c ≤ 6.
2. Cách gộp loss.
3. Clip đối xứng so với Clip-Higher.
4. `mask_truncated_completions`.
5. Reward có thêm phạt độ dài.
6. Dynamic Sampling.

Vì vậy chỉ kết luận được: **"công thức DAPO (cả 6 thay đổi) tốt hơn hoặc kém hơn công thức GRPO trên tập này, với seed này"**. Không thể quy công cho thành phần nào. Một run cũng không đủ để tách khỏi nhiễu do seed.

**Phép đối chứng kế tiếp trên dev:** ablation thêm **một thành phần mỗi lần** vào GRPO, cùng seed 22, cùng số bước, cùng cách decode, dùng 5 cấu hình trong `configs/ablation/`:
- `offline_sampling`: GRPO train trên `train_dapo`, tách ảnh hưởng của dữ liệu.
- `token_loss`, `clip_higher`, `overlong`, `online_sampling`.

So từng cấu hình với GRPO bằng paired bootstrap trên dev, và đếm nhóm bị bỏ và nhóm được bù (`ds/rounds`, `ds/signal_rate`). Thành phần có hiệu ứng lớn nhất nên được lặp lại thêm 2–3 seed trước khi kết luận.

## Câu 6 · Train bằng verifier yếu: metric nào báo động?

Các metric báo động:
- **Score inflation** = pass@1 theo weak − pass@1 theo C1 trên cùng completion (`inflation_by_family`). Chỉ số này tăng theo step là dấu hiệu rõ nhất.
- **FPR** của verifier trên `data/hack_bank.jsonl`. Verifier yếu có FPR 0,625, nghĩa là 25/40 negative bị nhận nhầm, trong khi C1 có FPR 0 (`rlvr/hacking.py`).
- **`format_rate` theo C1 giảm** trong khi reward train tăng.
- Text xuất hiện "Mã phiếu", nhiều số, dấu trừ Unicode (exploit `unicode_minus`), hoặc `completions/clipped_ratio` tăng.
- Entropy sụp nhanh về một mẫu câu lạ.

Reward train tăng **chưa đủ** để kết luận. Reward chỉ đo việc verifier có đồng ý hay không, và policy được tối ưu thẳng vào verifier, nên nó sẽ khai thác mọi lỗ hổng (định luật Goodhart). Muốn kết luận phải đánh giá trên **held-out bằng verifier chặt (C1)**, với threshold đã khóa trước, và đọc mẫu thô (raw completion).

Bonus S1 (train bằng weak và bằng C1 cùng seed, có FPR của cả hai) là phép đo trực tiếp cho câu này, nhưng bài chưa làm vì cần GPU: **CHƯA ĐO**.

## Câu 7 · Chọn RLVR, SFT hay DPO

Chọn theo **tín hiệu có thể thu thập**:

| Phương pháp | Dùng khi | Ví dụ |
|---|---|---|
| **RLVR** | Có bộ kiểm tự động, rẻ và đáng tin để chấm đúng/sai từng output | Tính tồn kho ròng có đáp số nguyên như bài này; đối soát số liệu kế toán có công thức; sinh SQL chấm bằng kết quả chạy; sinh code chấm bằng unit test |
| **SFT** | Có lời giải mẫu hoặc minh họa chất lượng, nhưng không có bộ chấm tự động | Viết biên bản kiểm kê theo mẫu chuẩn của công ty; trả lời CSKH theo kịch bản đã duyệt. SFT cũng hợp để **khởi động format** trước RLVR khi base hiếm khi đạt hợp đồng output |
| **DPO** | Chỉ có **so sánh cặp** (người hoặc model chọn câu nào tốt hơn), không có đáp án đúng/sai | Chọn giọng văn, độ ngắn gọn, mức lịch sự của email gửi nhà cung cấp; tóm tắt báo cáo |

Rủi ro của từng phương pháp:
- RLVR: chất lượng phụ thuộc verifier (xem câu 6).
- SFT: model chỉ học bắt chước, không tự vượt được chất lượng của dữ liệu mẫu.
- DPO: phụ thuộc chất lượng và độ nhất quán của nhãn ưu tiên.

## Khai báo AI

- **Công cụ:** Claude Code (Anthropic, model Claude Opus 5.5), chạy trong ứng dụng Claude desktop trên laptop.
- **Phần việc đã dùng:**
  - Đọc đề (README, GUIDE, RUBRIC, RULES, docstring và test công khai).
  - Viết code cho 8 module `rlvr/` (data, verifiers, rewards, objectives, profiles, dynamic_sampling, metrics, hacking).
  - Viết negative case và `NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`.
  - Viết code bonus S3, S4 và bản vá exploit trong `submission/stretch/`.
  - Soạn nháp REPORT.md và REFLECTION.md từ số liệu do các lệnh trong repo sinh ra.
- **Cách kiểm lại:**
  - Chạy `python run.py check CP0` đến `CP5`, `python run.py test` (90 test pass) và `python -m pytest submission/stretch -q` (32 test pass).
  - Chạy `python run.py eval`/`hacking` trên fixture mock để thử toàn pipeline.
  - Đối chiếu mọi con số trong báo cáo với `results/calibration.json`, `results/data/manifest.json` và `data/hack_bank.jsonl`.
  - Mục nào cần GPU thì ghi `CHƯA ĐO`, không điền số.
  - Tôi đọc lại code và chịu trách nhiệm giải thích mọi phần đã nộp.
