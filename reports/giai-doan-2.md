# Giai đoạn 2 · Đặc trưng, phong độ, rating, scraper FIA, test chống rò rỉ

Ngày 20/12/2026. Code viết lại từ đầu, tiếng Anh, nằm trong `src/f1pred/`. Lệnh chạy:

```bash
.venv/bin/python -I scripts/build_features.py          # tóm tắt từng buổi + đặc trưng 3 mốc (~5 phút)
.venv/bin/python -m pytest tests/                       # 40 test, ~40 giây
SCRIPT=scripts/download_fia.py scripts/run_in_tmux.sh --years 2026 2025 2024   # cập nhật tài liệu FIA
```

## 1. Cách chống rò rỉ được xây vào kiến trúc

| Lớp | Nội dung | Vì sao không rò rỉ |
|---|---|---|
| Mốc thời gian (`timeline.py`) | 3 giờ cắt mỗi chặng. **Trước cuối tuần**: 1 giờ trước FP1. **Sau chạy thử**: 30 phút sau khi buổi chạy thử trong dữ liệu kết thúc (FP2, hoặc FP1 ở chặng sprint). **Sau phân hạng**: 1 giờ trước giờ đua. | Thứ tự giữa các mốc và các buổi được test trên cả 196 chặng. |
| A · Tóm tắt từng buổi (`summaries.py`) | 9 bảng, 659 buổi, chạy 27 s. Mỗi dòng lấy dữ liệu của đúng 1 buổi và có giờ sẵn sàng = lúc buổi đó kết thúc. | Hàm của 1 buổi không đọc được buổi nào khác. |
| B · Đặc trưng (`features.py`) | 1 dòng cho mỗi tay đua × chặng × mốc. | Hàm chỉ nhận một "store" đã cắt tại giờ cắt. Mọi thống kê lịch sử được tính lại từ đó: k theo đường đua, rating, phong độ, độ tương đồng đường đua, độ bền. Không có thống kê nào tính sẵn trên toàn bộ dữ liệu. |

Một số dữ liệu có quy tắc công bố riêng:
- Grid xuất phát: 75 phút trước giờ đua.
- Danh sách tay đua đăng ký: 2 ngày trước FP1.
- Tài liệu FIA: theo giờ "Published on" trên trang FIA. Trang ghi "CET"; tôi đọc là UTC+1, tức cách hiểu muộn hơn vào mùa hè, để không bao giờ coi một tài liệu là có sẵn quá sớm.
- Dự báo thời tiết: bản chạy N ngày trước được coi là có sẵn 12 giờ sau giờ phát hành danh nghĩa.

## 2. Test chống rò rỉ (bước 1–3 của plan): 40/40 qua

Chạy trên 4 chặng cuối 2026 (R20–R23) × 3 mốc = 12 trường hợp.

| Test | Cách làm | Kết quả |
|---|---|---|
| Cắt dữ liệu theo thời điểm | Không dùng giờ sẵn sàng đã gán. Xác định buổi nào đã xong tại giờ cắt bằng chính thời gian từng vòng chạy trong dữ liệu timing. Buổi đang chạy dở thì chỉ dùng các vòng đã xong. | Tập buổi trùng khớp với giờ sẵn sàng ở cả 12 mốc. |
| So từng giá trị | Đặc trưng tính từ dữ liệu đã cắt so với đặc trưng chính thức. | 0 giá trị lệch. |
| Xáo trộn tương lai | Đổi kết quả, thời gian vòng, telemetry, cờ SC, thời tiết của mọi buổi sau giờ cắt. | Đặc trưng không đổi. |
| Đối chứng | Xáo trộn dữ liệu **trước** giờ cắt, tức là giả lập một vụ rò rỉ. | Test bắt được, nhiều đặc trưng thay đổi. Vậy test không phải lúc nào cũng "qua". |
| Chỉ đọc store | Chặn mọi lệnh đọc file khi đang ghép đặc trưng. | Hàm ghép không đọc gì ngoài store đã cắt. |

Trong quá trình làm, test này đã bắt được 3 buổi không có giờ của từng vòng (Bahrain 2018, Hungary 2018 FP2, Nürburgring 2020 FP2 bị huỷ vì sương mù). Tôi đã sửa bằng cách dùng thêm một đồng hồ khác trong dữ liệu timing.

Bước 4–5 của plan (độ chính xác ở từng mốc có hợp lý không, bảng dự đoán so với kết quả thật) cần model nên làm ở Giai đoạn 3. Kiểm tra sơ bộ bằng từng đặc trưng riêng lẻ (tương quan thứ hạng với vị trí về đích, 2022–2026):
- Trước cuối tuần: tốt nhất 0,59 (Elo).
- Sau chạy thử: chạy thử thêm 0,50.
- Sau phân hạng: tốt nhất 0,66 (phân hạng).

Mốc sớm không gần bằng mốc muộn, nên chưa có dấu hiệu rò rỉ.

## 3. Đặc trưng (84 / 95 / 108 cột ở 3 mốc, 3.964 dòng mỗi mốc)

| Nhóm | Đặc trưng chính | Mốc |
|---|---|---|
| Rating (baseline 2) | Elo tay đua + Elo xe. Xe bị kéo về trung bình khi luật đổi (2022, 2026). | Cả 3 |
| Phong độ | Điểm S (4 thành phần như plan), EWMA h = 6, không có trend, tay đua mới kéo về mức chung. Kèm chênh phân hạng và tốc độ đua với đồng đội. | Cả 3 |
| Sức mạnh xe | EWMA tốc độ phân hạng và tốc độ đua (đã hiệu chỉnh khí động bẩn) của đội. Dữ liệu trước lần đổi luật gần nhất chỉ tính 20%. Kèm test tiền mùa của năm đó. | Cả 3 |
| Hồ sơ xe | Tốc độ cua chậm, trung bình, nhanh; điểm phanh; tốc độ tối đa; tăng tốc 200→280 km/h. | Cả 3 |
| Động cơ | Rating theo hãng: trung bình các đội dùng chung động cơ (cách tách đã chốt ở Cổng 1). Có chỗ đánh dấu ADUO. | Cả 3 |
| Đường đua | Hồ sơ đường đua, độ hợp xe–đường (cua, đường thẳng), độ tương đồng liên tục với các đường khác, k theo đường đua, thời gian mất khi pit, tỷ lệ SC chung. | Cả 3 |
| Độ bền, xuất phát, lốp | Tỷ lệ bỏ cuộc theo đội, gain vòng 1 (làm mượt mạnh), độ mòn lốp theo đội. | Cả 3 |
| Nâng cấp FIA | Số nâng cấp vì hiệu năng theo vùng xe, cờ "nâng cấp lớn", số tích luỹ trong mùa. Nếu chưa có tài liệu thì để trống, không ghi 0. | Khi đã công bố |
| Thời tiết | Dự báo cho 2 giờ đua (nhiệt độ, mưa, gió, độ ẩm, mây, mật độ không khí, nhiệt độ mặt đường ước tính). Kèm cờ "mô phỏng" cho các mùa trước 2024. | Cả 3 |
| Chạy thử | Vòng nhanh nhất, chạy dài (đã hiệu chỉnh xăng bằng k theo đường đua), chênh với đồng đội, tốc độ cua từ telemetry. | Sau chạy thử |
| Phân hạng, sprint | Tốc độ, ideal lap, vị trí, grid, phạt grid, xuất phát từ pit, kết quả và tốc độ sprint, cờ "phân hạng ướt, dự báo đua khô". | Sau phân hạng |

## 4. Kiểm chứng phong độ theo plan

Plan yêu cầu dự báo phong độ phải chính xác hơn 2 cách đơn giản. Tôi so trên cùng các chặng 2019–2026 (3.359 dòng):

| Cách dự báo | Tương quan với S thật | Đoán đúng ai hơn đồng đội |
|---|---|---|
| "Giống chặng trước" | 0,346 | 61,5% |
| "Trung bình cả mùa" | 0,485 | 69,0% |
| **EWMA h = 6 (đã duyệt)** | **0,483** | **68,8%** |
| EWMA h = 6, các mùa trước chỉ tính 30% | 0,495 | chưa đo |

EWMA hơn rõ "giống chặng trước" và có số ngay từ chặng 1 của mùa. Nhưng nó chỉ **ngang** "trung bình cả mùa". Nếu giảm trọng số các mùa trước xuống 30% thì EWMA hơn cả hai cách. Thay đổi này đã có sẵn trong code dưới dạng một tham số, mặc định vẫn giữ đúng công thức đã duyệt (xem quyết định 1).

## 5. Scraper FIA

- Trang FIA chỉ có **Car Presentation Submissions từ 2024**. Tôi đã quét hết 2019–2026: các năm trước 2024 không có tài liệu này.
- Đã tải 70 file:
  - 2024: 23/24 chặng; Saudi Arabia 2024 không có bài nộp, chỉ có tài liệu thủ tục.
  - 2025: 24/24.
  - 2026: 23/23.
- Đọc được 723 bài nộp của đội và 1.220 linh kiện: 805 vì hiệu năng, 302 riêng cho đường đua, 39 độ bền.
- Dùng 268 request, chờ 10 s giữa mỗi request theo robots.txt, không có lỗi.
- Khoảng 6% số dòng có lý do nâng cấp không đọc rõ, vì bảng trong PDF bị lệch cột. Các dòng này được xếp vào nhóm "khác" và không tính là nâng cấp hiệu năng.
- Phân tích EDA mà plan yêu cầu (`notebooks/09_fia_upgrades`): sau một nâng cấp lớn, tốc độ phân hạng của đội ở 3 chặng sau tốt hơn khoảng **0,11% thời gian vòng** so với các đội không nâng cấp (sai số chuẩn 0,06; 140 và 407 trường hợp).
  - Tác động có ở 2025 và 2026, không thấy ở 2024.
  - Tín hiệu có nhưng nhỏ; Giai đoạn 3 sẽ để backtest quyết định có giữ không.

## 6. Còn thiếu, hoặc là giả định cần biết

1. **ADUO:** chưa có danh sách hãng động cơ nào được ADUO và từ chặng nào. Cột này đang để trống trong `src/f1pred/static/power_units.csv`. Tôi không tự điền vì chưa kiểm chứng được nguồn chính thức.
2. **Phạt grid vì thay linh kiện động cơ** biết trước cuối tuần: chưa đọc từ tài liệu FIA. Ở mốc sau phân hạng đã có qua cột grid trừ vị trí phân hạng.
3. **Gia tốc xuất phát** (0–100 km/h): chưa đưa vào. Đặc trưng này cần telemetry cả cuộc đua (hiện chỉ lưu vòng nhanh nhất); gain vòng 1 đã thay một phần.
4. **Danh sách tay đua:** lấy từ danh sách xuất phát. Tay đua thay thế được công bố muộn trong cuối tuần là sai lệch nhỏ đã biết.
5. **Tốc độ phân hạng khi trời đổi:** vòng nhanh nhất có thể đến từ Q1 lúc đường khô hơn (ví dụ Brazil 2026). Cột vị trí phân hạng không bị ảnh hưởng.
6. **Thời tiết trước 2024 là mô phỏng.** Sai số dự báo được lấy mẫu từ 2024–2026, đúng phương án đã duyệt. Có cờ để model phân biệt.
7. Các hằng số (K của Elo, mức kéo về khi đổi luật, half-life của xe 4, độ bền 12) là giá trị khởi đầu. Giai đoạn 3 sẽ chỉnh bằng backtest walk-forward.

## 7. Cần bạn quyết định

1. **Phong độ:** đổi trọng số các mùa trước từ 100% xuống 30% (tương quan 0,483 → 0,495, hơn cả 2 baseline)? **Đã duyệt 23/12, đã áp dụng.**
2. **ADUO:** bạn điền giúp danh sách (hãng, chặng bắt đầu) nếu biết nguồn; nếu không thì để trống.
3. **Duyệt Giai đoạn 2** để sang Giai đoạn 3: LambdaRank + XGBoost, Monte Carlo, model DNF, walk-forward 2025–2026, bước 4–5 của test rò rỉ. Mục tiêu Cổng 2: vượt baseline và qua test rò rỉ.
