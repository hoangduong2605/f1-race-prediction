# Giai đoạn 3: Model và đánh giá (báo cáo Cổng 2)

Ngày 23/12/2026. Bảng đầy đủ ở [phase3/tables.md](phase3/tables.md), biểu đồ hiệu chỉnh ở [phase3/calibration.png](phase3/calibration.png).
Code: `src/f1pred/models/`, chạy lại bằng `scripts/run_backtest.py --tune 40 --walk --sim`, mất khoảng 30 phút.

**Kết luận:** cả 3 mốc đều vượt baseline trên tập test 2025–2026, và các test rò rỉ đều qua. Đề xuất duyệt Cổng 2. Điểm yếu ghi ở mục 6.

## 1. Đã làm gì

- **Áp trọng số mùa trước 30%** (đã duyệt 23/12), build lại đặc trưng. Các test cũ vẫn qua.
- **Ranker:** LightGBM LambdaRank kết hợp XGBoost `rank:ndcg`, mỗi mốc một model riêng.
  - Điểm của hai model được chuẩn hoá z trong từng chặng rồi lấy trung bình có trọng số.
  - Chỉ học thứ tự của các xe hoàn thành. DNF do model DNF và mô phỏng xử lý.
- **Trọng số thời gian:** mỗi năm lùi về trước nhân hệ số `decay`, các mùa luật 2026 nhân thêm `reg_bonus`.
- **Model DNF:** logistic (13 đặc trưng, L2 mạnh) so với LightGBM nhị phân. Model được chọn theo log loss trên 2023–24, và logistic thắng ở cả 3 mốc.
- **Monte Carlo, 10.000 lượt mỗi chặng:**
  - hiệu suất = điểm + σ·nhiễu;
  - có Safety Car (theo tỷ lệ SC của đường đua) thì nhiễu tăng thêm `sc_boost`;
  - rút DNF theo P(DNF);
  - kết quả gồm P(thắng), P(podium), P(top 10) và phân phối vị trí.
  - σ và sc_boost được khớp theo likelihood trên 2023–24.
- **Hiệu chỉnh xác suất:** đã thử isotonic, nhưng khi fit trên 2023 và chấm trên 2024 thì log loss tệ hơn ở cả 9/9 trường hợp. Vì vậy **dùng xác suất Monte Carlo thô**; việc khớp σ theo likelihood đã đóng vai trò hiệu chỉnh. Quyết định này dựa trên mùa kiểm định, không dựa trên dữ liệu test.
- **Optuna:** 40 lượt mỗi mốc, chỉ chạy walk-forward trên 2023–2024. 2025–2026 không được dùng cho bất kỳ lựa chọn nào. Mức tăng so với cấu hình mặc định nhỏ, khoảng +0,01 cho Spearman cộng NDCG.
- **Walk-forward:** với mỗi chặng k (2022 R1–5 và 2023–2026, tổng 98 chặng), train lại toàn bộ chỉ trên các chặng trước k.

## 2. Kết quả trên tập test 2025–2026 (47 chặng)

| Mốc | Phương pháp | Spearman | NDCG@10 | Đoán đúng người thắng | Đúng podium /3 | Đúng top 10 /10 | Sai số vị trí TB |
|---|---|---|---|---|---|---|---|
| Trước cuối tuần | **model** | **0,608** | **0,861** | **27,7%** | **1,79** | **7,45** | **3,86** |
| | Elo | 0,583 | 0,848 | 21,3% | 1,53 | 7,34 | 3,99 |
| Sau chạy thử | **model** | **0,638** | **0,872** | **31,9%** | **1,81** | **7,55** | **3,61** |
| | Elo | 0,583 | 0,848 | 21,3% | 1,53 | 7,34 | 3,99 |
| Sau phân hạng | **model** | **0,695** | 0,893 | 57,4% | **2,09** | **7,77** | **3,20** |
| | Grid | 0,659 | 0,892 | **66,0%** | 2,02 | 7,72 | 3,34 |
| | Thứ tự phân hạng | 0,683 | **0,895** | 63,8% | 1,98 | 7,77 | 3,23 |

Chênh lệch Spearman theo cặp từng chặng (model trừ baseline):

| Mốc | So với | Chênh TB | Sai số chuẩn | t | Model hơn / kém (số chặng) |
|---|---|---|---|---|---|
| Trước cuối tuần | Elo | +0,025 | 0,012 | 1,98 | 30 / 16 |
| Sau chạy thử | Elo | +0,055 | 0,013 | 4,40 | 33 / 14 |
| Sau phân hạng | Grid | +0,037 | 0,015 | 2,41 | 33 / 14 |

**Xác suất** (log loss trên test; càng thấp càng tốt; "tỷ lệ gốc" là đoán cùng một xác suất cho mọi tay đua):

| Mốc | P(thắng) | P(podium) | P(top 10) |
|---|---|---|---|
| Trước cuối tuần | 0,125 | 0,241 | 0,512 |
| Sau chạy thử | 0,124 | 0,235 | 0,494 |
| Sau phân hạng | 0,087 | 0,200 | 0,463 |
| Tỷ lệ gốc | 0,194 | 0,414 | 0,693 |

## 3. 5 chặng đầu sau đổi luật (2022, 2026)

- Trước cuối tuần và sau chạy thử: model hơn Elo rõ. Ví dụ năm 2026, trước cuối tuần đạt Spearman 0,52 so với 0,46 của Elo.
- Sau phân hạng: model **kém** grid và thứ tự phân hạng một chút.
  - 2022: 0,51 so với 0,53.
  - 2026: 0,67 so với 0,70–0,72.
- Nguyên nhân: đầu mùa luật mới thì dữ liệu cũ dẫn sai hướng, và thứ tự phân hạng là thông tin tốt nhất. Chỉ có 5 chặng nên độ nhiễu lớn.

## 4. Test rò rỉ dữ liệu

| Test | Kết quả |
|---|---|
| Bước 1–3, mức đặc trưng (từ GĐ2: cắt bớt và làm nhiễu dữ liệu tương lai) | 40/40 qua |
| Mức model: xáo kết quả và đảo DNF của chính chặng đó và các chặng sau, rồi train lại | Dự đoán không đổi (2026 R22 trước cuối tuần, R23 sau phân hạng). Qua |
| Đối chứng dương: xáo kết quả các chặng 2026 trước đó | Dự đoán thay đổi, nghĩa là test có tác dụng. Qua |
| Bước 4, độ hợp lý: độ chính xác trước cuối tuần phải thấp hơn rõ so với sau phân hạng | Spearman 0,608 / 0,638 / 0,695, tỷ lệ trước/sau = 0,87. Qua |
| SHAP trước cuối tuần (model train trước R20) | Đứng đầu là Elo, nhịp đua của đội (EWMA), độ mạnh ở cua nhanh, rating xe. Không có đặc trưng nào của cuối tuần đang dự đoán. Hợp lý |
| SHAP sau phân hạng | Đứng đầu là grid, vị trí phân hạng, nhịp đua của đội. Hợp lý |

Tổng cộng **46/46 test qua**.

**Bước 5: 4 chặng cuối 2026**, mỗi chặng dùng model train lại chỉ với dữ liệu trước nó. Dưới đây là mốc sau phân hạng; cả 3 mốc có trong tables.md.

| Chặng | Top 3 theo P(thắng) | Podium thật | Đúng podium | Spearman |
|---|---|---|---|---|
| R20 | NOR 47%, ANT 23%, RUS 13% | NOR, VER, HAD | 1 | 0,92 |
| R21 | VER 41%, NOR 25%, RUS 15% | VER, NOR, PIA | 2 | 0,62 |
| R22 | RUS 37%, ANT 26%, NOR 16% | ANT, RUS, PIA | 2 | 0,84 |
| R23 | ANT 33%, VER 20%, HAD 20% | VER, PIA, ANT | 2 | 0,84 |

Ở mốc trước cuối tuần, model đoán đúng người thắng 2/4 chặng (VER ở R21 và R23). Spearman 0,70–0,89, không cao bất thường.

## 5. Model DNF

- Cả hai model DNF chỉ nhỉnh hơn tỷ lệ gốc rất ít: log loss khoảng 0,38–0,39 so với 0,399.
  - Trên test, LightGBM tốt hơn logistic một chút.
  - Ở mốc sau phân hạng, logistic không hơn tỷ lệ gốc.
- DNF phần lớn là ngẫu nhiên. Vai trò chính của nó trong mô phỏng là làm xác suất "rộng" đúng mức.

## 6. Điểm yếu, ghi để xử lý ở GĐ4–5

1. **Đoán người thắng sau phân hạng kém grid** (57% so với 66%), dù model tốt hơn ở toàn bộ thứ tự. Model đánh giá thấp lợi thế vị trí pole.
2. **Xác suất thắng của người được đánh giá cao quá thận trọng.** Ở mốc sau phân hạng, nhóm dự đoán 50–70% thắng thực tế 77%. Nguyên nhân là mô phỏng dùng một mức nhiễu σ chung cho cả đoàn. Hướng sửa: nhiễu theo hạng, hoặc hiệu chỉnh riêng P(thắng) khi đã có đủ dữ liệu kiểm định.
3. **5 chặng đầu mùa luật mới** (gồm Bahrain 2027): sau phân hạng nên tin thứ tự phân hạng nhiều hơn. Có thể pha thêm grid vào đầu mùa.
4. Optuna chỉ tăng rất ít. Model chủ yếu dựa vào chất lượng đặc trưng, không dựa vào tham số.
5. Còn tồn từ GĐ2: danh sách ADUO trống, chưa đọc án phạt động cơ trước cuối tuần, chưa có độ tăng tốc xuất phát.

## 7. Chờ duyệt

**Cổng 2: vượt baseline và qua test rò rỉ dữ liệu.** Nếu duyệt thì sang GĐ4: Streamlit, GitHub Actions, README, dữ liệu chạy thử trước mùa 24–27/2.
