# Giai đoạn 1 · Báo cáo kiểm chứng công thức (Cổng 1)

Ngày 20/12/2026. Dữ liệu: 2018–2026, 647 buổi FastF1 (408.675 vòng), Jolpica 196 chặng.
Chi tiết và biểu đồ nằm trong `notebooks/01–08` (`.ipynb` có sẵn kết quả; `.py` là bản dễ đọc).
Phần thời tiết (notebook 07) và test tiền mùa 2022–2025 được bổ sung tối 20/12, sau khi tải xong (mục 6 và 7).

Cách đọc "lặp lại": tách các chặng của một mùa thành chặng lẻ và chặng chẵn, rồi tính tương quan giữa hai nửa.
Tương quan cao nghĩa là chỉ số đo được một đặc điểm thật, không phải do may rủi.

## 1. Tóm tắt: giữ, sửa, bỏ

| # | Công thức trong plan | Kết quả trên dữ liệu thật | Đề xuất |
|---|---|---|---|
| Lọc | 6 quy tắc vòng sạch | Đua giữ 81% số vòng. Ngưỡng 107% gần như không đổi kết quả (103% → 115%: giữ 80–81,5%). Quy tắc 6 (cách xe trước ≥ 1,5 s) loại thêm 32% vòng đua. | Giữ quy tắc 1–5. **Quy tắc 6 không dùng để lọc**, chuyển thành hiệu chỉnh khí động bẩn (mục 3). |
| 1 | Tốc độ phân hạng (% chậm hơn pole), ideal lap, chênh đồng đội | Chênh phân hạng với đồng đội lặp lại **0,74**. Ideal lap nhanh hơn vòng tốt nhất trung bình 0,05 s (90% dưới 0,21 s). | Giữ. Chặn các khoảng cách > 3% (mưa, sự cố). |
| 2 | Tốc độ chạy dài FP, hiệu chỉnh xăng k = 0,03–0,06 s/vòng | **k thật = 0,057 s/vòng** (trung vị, IQR 0,044–0,072), gồm cả xăng và đường bám dần. Đường đua giải thích 45% chênh lệch của k. Chạy dài FP2 tương quan 0,63 với tốc độ đua (phân hạng: 0,80), và **vẫn có thêm thông tin sau khi đã biết phân hạng** (0,20, dương ở cả 9 mùa). | Giữ. k tính theo % thời gian vòng **cho từng đường đua**, kéo về mức của mùa. |
| 3 | Độ mòn lốp β | Trung vị 0,05 s/vòng cho mỗi vòng tuổi lốp. β theo đội lặp lại 0,6–0,87 ở 6/9 mùa; 2018, 2020, 2023 gần 0. | Giữ, có làm mượt (shrinkage). |
| 4 | Tốc độ đua | Chênh tốc độ đua với đồng đội lặp lại **0,67**. | Giữ. |
| 5 | Gain vòng 1 | Lặp lại yếu: **0,25**; mùa này sang mùa sau 0,1–0,56. Thời gian 0–100 km/h (2025–26) tương quan −0,21 với gain. | Giữ nhưng làm mượt mạnh, trọng số thấp. |
| 6 | Độ khó vượt của đường đua | Hai cách đo (số lần vượt, tương quan grid–kết quả) **không khớp nhau** (−0,22), và cả hai đều không ổn định qua các năm (0,1–0,3). Chỉ Monaco rõ ràng. | **Bỏ chỉ số riêng.** Để model tự học trọng số của grid; nếu dùng thì gộp nhiều năm và làm mượt rất mạnh. |
| 7 | Thời gian mất khi pit | 19–31 s tuỳ đường đua; tương quan năm này với năm sau 0,43–0,83 đến 2022, rồi giảm còn 0,2–0,36 và −0,01 ở 2025→2026; khớp với thời gian pit lane của Jolpica (0,53). | Giữ, dùng trung vị nhiều năm. |
| 8 | Xác suất Safety Car theo đường đua (làm mượt) | 77% số cuộc đua có SC/VSC/cờ đỏ. Khi kiểm tra trên mùa bị giấu (leave-one-season-out), **tỷ lệ chung của mọi đường đua dự đoán tốt hơn** mọi mức làm mượt theo đường đua (log loss 0,557 so với 0,563 khi m = 20 và 0,60 khi m = 3). | **Bỏ xác suất theo đường đua**, dùng tỷ lệ chung. |
| 9 | DNF: hỏng xe theo đội, va chạm theo tay đua | **Từ 2023 Jolpica và FastF1 chỉ ghi "Retired"**, không còn lý do bỏ cuộc. 2018–22: tỷ lệ hỏng xe theo đội không ổn định. Tỷ lệ bỏ cuộc chung theo đội thì ổn định (0,3–0,6 mùa này sang mùa sau). | Dùng **tỷ lệ bỏ cuộc chung theo đội** (EWMA). Tách nguyên nhân thì phải đọc thêm thông báo điều hành (xem quyết định 3). |
| 10 | Kỹ năng trời ướt | Chỉ có 17 chặng ướt trong 9 mùa; mỗi tay đua tối đa 17 chặng. Bằng chứng yếu. | Giữ với làm mượt mạnh, hoặc bỏ. Kiểm tra lại bằng backtest. |
| 11 | Tốc độ đường thẳng × độ "ăn động cơ" | Tương quan −0,10 (đúng chiều dự kiến), cùng chiều ở 7/9 mùa. Nhỏ nhưng nhất quán. | Giữ, để backtest quyết định. |
| 12 | Phân nhóm đường đua (k-means) | Cấu trúc nhóm yếu (silhouette 0,22–0,25). Nhóm 2018–21 và 2022–26 khác nhau nhiều (ARI 0,32). | **Thay nhóm cứng bằng độ tương đồng liên tục** (mượn lịch sử từ các đường đua gần nhất theo đặc trưng telemetry). |
| 13 | Sprint và test tiền mùa | Kết quả sprint tương quan 0,38–0,60 với cuộc đua; phân hạng chính 0,37–0,79, tốt hơn từ 2023. Test 2026: thứ hạng tốc độ đội gần như trùng với 5 chặng đầu (0,95–0,98), nhưng mới có 1 mùa. | Giữ. Đánh giá lại test khi đã xử lý xong 2020–2025. |
| Phong độ | EWMA, half-life h = 4, cộng xu hướng φ·trend | h = 4 → 0,495; h = 6–8 → 0,497 (gần như phẳng); trung bình cả mùa 0,493; "giống chặng trước" 0,357. **Thêm xu hướng làm dự báo kém đi** (φ = 0 tốt nhất; φ = 1 → 0,50; φ = 2 → 0,43). | h = 6, **bỏ trend**. Khoảng cách với đồng đội chủ yếu là đặc tính ổn định, ít "phong độ nhất thời". |

## 2. Telemetry chi tiết

| Yếu tố | Kết quả | Đề xuất |
|---|---|---|
| Tần số mẫu | Car data và position data mỗi nguồn khoảng 4 Hz; ghép lại cách nhau khoảng 0,13 s (10–40 m ở tốc độ đua). | Mọi chỉ số theo mét chỉ chính xác đến mức đó. |
| Hồ sơ xe theo loại cua | Tốc độ tối thiểu ở cua chậm, trung bình, nhanh của từng đội lặp lại **0,91–0,94**. Sau khi trừ mức chung của đội, "hình dạng" hồ sơ vẫn lặp lại 0,61–0,82. | Giữ. Đây là tín hiệu mạnh nhất về xe. |
| Điểm phanh so với đồng đội | Lặp lại 0,53; chênh trung vị 10 m mỗi cua (gần độ phân giải). | Giữ, trọng số thấp. |
| Độ ổn định (độ lệch vòng sạch) | Không lặp lại (0,05). | **Bỏ.** |
| Khí động bẩn | Bám dưới 0,5 s: chậm thêm 0,55 s/vòng (2018–21), 0,23 (2022–25), 0,25 (2026). Ở 0,5–1 s: 0,34 → gần 0 từ 2022. | Hiệu chỉnh theo từng thời kỳ luật. |
| Đường bám dần | Phân hạng nhanh dần khoảng 0,3 s mỗi 10 phút. Ở buổi chạy thử bị lẫn với lượng xăng. | Dùng cho phân hạng; với buổi chạy thử thì cẩn thận. |
| Mini-sector 2026 | Mercedes thắng 21% mini-sector, Red Bull 14%, Alpine 13%. | Dùng làm bản đồ điểm mạnh/yếu. |
| Xuất phát | 0–100 km/h khoảng 2,5–2,6 s tính từ lúc xe chuyển bánh; nhanh hơn thì lên được vị trí ở vòng 1 (−0,21). | Giữ, trọng số thấp. |

### Động cơ 2026 (notebook 08)

- Clipping có thật và đo được: ở vòng phân hạng nhanh nhất, xe 2026 mất trung vị 7 km/h trên mỗi đoạn thẳng dù vẫn đạp hết ga; năm 2025 là 0.
- **Honda (Aston Martin) yếu nhất rõ rệt**: tăng tốc 200→280 km/h chậm nhất (+1,0 độ lệch chuẩn) và tốc độ tối đa thấp nhất (−1,8). **Mercedes mạnh nhất.**
- Các chỉ số lặp lại tốt: tốc độ tối đa 0,93, tăng tốc 0,70. Thứ hạng hãng động cơ giữa nửa đầu và nửa sau mùa: 0,70–0,80.
- Clipping lặp lại theo đội (0,87) nhưng **không theo hãng động cơ** (0,10). Đó là cách mỗi đội quản lý năng lượng, không phải sức mạnh động cơ.
- Ý định tách động cơ khỏi khí động học bằng tốc độ ở cua nhanh **không dùng được**: đội nhanh ở cua nhanh cũng tăng tốc tốt hơn (hệ số −0,5), vì xe tốt thì tốt mọi mặt. Cần cách khác, ví dụ so các đội dùng chung động cơ với nhau.

## 3. Sửa lại báo cáo Giai đoạn 0

Ở Giai đoạn 0 tôi báo kênh `DRS` năm 2026 luôn bằng 0 và không có kênh Active Aero. Kết luận đó dựa trên một buổi phân hạng nên chưa đầy đủ.
Khi kiểm tra toàn mùa 2026: **chỉ cuộc đua Mexico (R19)** có kênh này khác 0, ở 100% số mẫu, với giá trị mã hoá theo bit (17/23, 49/55, ..., 249/255).
Bit "+6" bật đúng lúc xe chạy hết ga ở khoảng 314 km/h, nhiều khả năng là trạng thái straight mode / Active Aero. Các buổi khác đều bằng 0.
Overtake Mode chỉ có trong thông báo điều hành ("OVERTAKE ENABLED/DISABLED", "STRAIGHT MODE – LOW GRIP").
Vì chỉ có ở 1 buổi, tín hiệu này chưa dùng làm đặc trưng được.

## 4. Dữ liệu đã bổ sung và còn thiếu

- **Đã tải xong:** vị trí góc cua (MultiViewer) cho 192 chặng, test tiền mùa 2026.
- **Thiếu vị trí góc cua:** Mugello 2020, Sakhir 2020 (đường vòng ngoài), Tây Ban Nha (Madrid) 2026 và Bahrain 2026. API không có; có thể mượn hình học từ năm khác.
- **Test tiền mùa:** có dữ liệu cho 2022 (Bahrain, thiếu thời tiết) và 2023–2026. FastF1 không hỗ trợ test 2018–2021 và Barcelona 2022.
- **Thời tiết Open-Meteo:** đã tải xong cho 196 chặng (ERA5 2018–2026; dự báo cũ 2021–2026).
- **Dự báo cũ (leak-free):** bộ đủ biến, gồm cả mưa, của bản dự báo 1–5 ngày trước **chỉ có từ 2024**. 2021–2023 chỉ có một phần. Xem quyết định 4.
- **Gió dọc đường thẳng:** toạ độ X/Y của FastF1 là hệ toạ độ riêng của đường đua, chưa chắc hướng về phía bắc. Notebook 07 kiểm tra việc này khi có dữ liệu thời tiết. Nếu không hướng bắc thì cần thêm nguồn hình học đường đua có toạ độ thật.
- **Phân tích nâng cấp xe (FIA)** cần scraper, thuộc Giai đoạn 2 theo plan, nên chưa làm.

## 5. Quyết định ở Cổng 1

**Đã duyệt ngày 20/12/2026: theo đề xuất cho mục 1–5 dưới đây, cùng phần bổ sung thời tiết và test tiền mùa (mục 6–7).** Mục 6 đã chốt: viết lại từ đầu, repo tiếng Anh, trên 10 giờ/tuần.

1. **Duyệt các thay đổi công thức** ở bảng 1 và 2:
   - k theo đường đua;
   - phong độ: h = 6, bỏ trend;
   - SC dùng tỷ lệ chung;
   - DNF dùng tỷ lệ chung theo đội;
   - bỏ độ ổn định và chỉ số độ khó vượt;
   - thay k-means bằng độ tương đồng liên tục;
   - quy tắc 6 chuyển thành hiệu chỉnh khí động bẩn.
2. **Quy tắc 6:** lọc bỏ vòng bám đuôi (mất 32% dữ liệu) hay hiệu chỉnh (đề xuất: hiệu chỉnh).
3. **Lý do bỏ cuộc 2023–2026:** chấp nhận không có lý do (đề xuất), hay viết thêm phần đọc thông báo điều hành để đoán hỏng xe / va chạm?
4. **Thời tiết để train:** chỉ dùng dự báo cũ thật cho 2024–2026 và để model học phần thời tiết trên khoảng 70 chặng; hay dùng thời tiết đo được 2018–2023 cộng sai số dự báo mô phỏng từ 2024–2026 (đề xuất: cách thứ hai, kèm test rò rỉ).
5. **Gió:** nếu toạ độ không hướng bắc, có thêm nguồn hình học đường đua công khai không (đề xuất: có, chỉ đọc số liệu)?
6. Ba việc còn treo từ trước: dùng lại code cũ hay viết lại, ngôn ngữ repo/app, số giờ mỗi tuần.

## 6. Thời tiết (notebook 07, bổ sung 20/12)

| Kiểm tra | Kết quả | Đề xuất |
|---|---|---|
| ERA5 (Open-Meteo) so với FastF1 đo tại đường đua | Nhiệt độ không khí: lệch trung bình −0,7 °C, sai số trung bình 1,15 °C, tương quan 0,96. Mưa có/không khớp 87%. Gió khớp kém (0,42). Một số đường đua lệch ổn định (Las Vegas −4,8 °C). | Dùng ERA5 cho 2018–2023 như đã duyệt, cộng hiệu chỉnh lệch theo đường đua. |
| Dự báo cũ có những gì | Bộ đủ biến của bản dự báo 1–5 ngày trước có ở 100% chặng 2024–2026. 2021–2023 chỉ có nhiệt độ (86% số chặng); mưa, gió, độ ẩm gần như không có. | Đúng như phương án đã duyệt: thời tiết đo được 2018–2023 cộng sai số dự báo mô phỏng. |
| Sai số dự báo theo số ngày trước (2024–2026) | Nhiệt độ: 1,4 °C (1 ngày trước) → 1,8 °C (5 ngày trước). Mưa (73 chặng, ít chặng mưa): bắt đúng 33–67%, báo động giả 40–67%. Bản "historical forecast" sai số 0,89 °C, gần như là thời tiết đo được nên sẽ rò rỉ nếu dùng để train. | Mô phỏng sai số từ các con số này. Dự báo mưa nhiễu nên chỉ dùng như xác suất, không dùng như có/không. |
| Nhiệt độ mặt đường | Thường cao hơn không khí khoảng 11–13 °C. Độ mây chỉ giải thích một phần (−0,14). | Dự báo nhiệt độ mặt đường bằng nhiệt độ không khí + mức chênh theo đường đua. |
| Nhiệt độ mặt đường × độ mòn lốp | Tổng thể gần như không có tác động. Đội "sợ nóng" không lặp lại (−0,05). | **Bỏ đặc trưng "đội sợ nóng".** |
| Mật độ không khí | Mexico thấp nhất (0,92 kg/m³; các đường khác từ 1,08). Không khí loãng hơn → tốc độ tối đa cao hơn (−0,28). | Giữ. |
| Gió dọc đường thẳng | Thử mọi góc xoay của hệ toạ độ: tương quan giữa gió ngược và tốc độ tối đa chỉ tối đa 0,05. Tác động quá nhỏ để đo, nên cũng không xác định được hệ toạ độ có hướng bắc không. | **Hoãn đặc trưng gió** đến sau Bahrain; chưa cần thêm nguồn hình học đường đua. |
| Phân hạng ướt, đua khô (và ngược lại) | Tương quan grid–kết quả giảm từ 0,64 (cả hai khô) xuống 0,54–0,55 khi điều kiện khác nhau; 0,46 khi cả hai ướt. | Giữ cờ "điều kiện khác nhau" để model giảm trọng số grid. |

## 7. Test tiền mùa (bổ sung 20/12)

Thứ hạng tốc độ đội ở test so với 5 chặng đầu (thứ hạng; tương quan với cả mùa trong ngoặc):

| Năm | Vòng nhanh nhất | Chạy dài |
|---|---|---|
| 2022 | 0,59 (0,67) | 0,27 (0,18) |
| 2023 | 0,32 (0,35) | 0,60 (0,75) |
| 2024 | 0,41 (0,28) | 0,43 (0,32) |
| 2025 | 0,65 (0,59) | 0,52 (0,41) |
| 2026 | 0,98 (0,92) | 0,95 (0,92) |

Năm 2026 test gần như trùng hoàn toàn với mùa giải, vì luật mới tạo khoảng cách lớn giữa các đội.
Các năm luật ổn định (2022–2025) chỉ ở mức trung bình. 2027 là năm thứ hai của bộ luật, nên dự kiến gần với 2023–2025 hơn: test có ích nhưng giữ trọng số thấp như plan.
