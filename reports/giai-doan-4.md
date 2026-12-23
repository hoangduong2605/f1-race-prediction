# Giai đoạn 4: App, tự cập nhật, README (báo cáo ngày 23/12/2026)

**Tóm tắt:** phần lõi của GĐ4 đã chạy được trên máy: dự đoán chặng sắp tới, app Streamlit, cập nhật tự động, README và CI. Còn lại 3 việc:
- Đưa lên GitHub và Streamlit Cloud: cần tài khoản của bạn.
- Chọn nơi chạy cập nhật tự động: cần bạn quyết định (mục 4).
- Dữ liệu chạy thử 24–27/2: pipeline đã sẵn, đến ngày sẽ tự chạy.

## 1. Đã làm

| Phần | Nội dung | File |
|---|---|---|
| Dự đoán chặng bất kỳ | Đủ 6 đầu ra theo plan: thứ tự kèm khoảng dao động (P10–P90), P(thắng/podium/top 10/DNF), phong độ 0–100 kèm xu hướng, bối cảnh chặng, so kè đồng đội, SHAP từng tay đua. Mỗi lượt khoảng 2–5 s | `src/f1pred/predict.py`, `scripts/predict.py` |
| Nhật ký dự đoán | `predictions/log.csv` và `scores.csv`. Dự đoán tạo sau khi cuộc đua bắt đầu được gắn nhãn **backfill**, để log công khai luôn trung thực | `predictions/` |
| Lịch dự phòng 2027 | Jolpica và FastF1 **chưa có lịch 2027** (kiểm tra ngày 23/12). Đã thêm Bahrain 12–14/3 (sprint), giờ các buổi ước tính theo các năm trước. Khi Jolpica có lịch, hệ thống tự chuyển sang lịch thật (lịch được tải lại mỗi ngày) | `static/calendar_fallback.csv` |
| Đội hình khi chưa có entry list | Ưu tiên lấy từ chạy thử trước mùa: mỗi đội 2 tay đua chạy nhiều vòng nhất. Kiểm chứng: **khớp 100%** với chặng 1 của 2024, 2025, 2026. Trước khi có dữ liệu chạy thử thì chép đội hình chặng cuối 2026 và sửa bằng `entry_overrides.csv` | `features.py` |
| Thời tiết trực tiếp | Dự báo Open-Meteo cho chặng trong vòng 16 ngày, tải tối đa 6 giờ một lần, mỗi file gắn giờ phát hành | `download_season.py --sources forecast` |
| Cập nhật tự động | `update.py` chạy theo thứ tự: tải dữ liệu, xử lý buổi mới (buổi lúc tải còn thiếu dữ liệu sẽ được xử lý lại khi đủ), build đặc trưng sau mỗi cuộc đua, dự đoán mốc mới nhất, chấm điểm log. Chỉ dự đoán lại khi đầu vào đổi. Có khoá để không chạy chồng. Thiếu token F1TV thì báo và bỏ qua FastF1, không treo | `scripts/update.py`, `deploy/f1-update.*` |
| App Streamlit | 6 tab: Prediction, Driver form, Race context, Teammates, Why? (SHAP), Track record (log và backtest so với baseline). App chỉ đọc file CSV/JSON, không gọi FastF1 | `app/streamlit_app.py` |
| CI | GitHub Actions chạy test model và test app. Các test cần dữ liệu cục bộ tự bỏ qua trên GitHub | `.github/workflows/ci.yml` |
| README | Tiếng Anh: kết quả, cách chống rò rỉ, sơ đồ kiến trúc, cách chạy, nguồn dữ liệu và ghi chú không liên kết với F1. Kèm biểu đồ backtest | `README.md`, `docs/img/` |

## 2. Kiểm chứng

- Điểm do pipeline dự đoán mới tính **trùng hoàn toàn** với walk-forward ở GĐ3 (2026 R23, chênh 0,0).
- **49/49 test qua.** Test mới gồm: app render mọi chặng × mốc không lỗi, đội hình từ chạy thử, giờ buổi của chặng sắp tới.
- Mô phỏng môi trường GitHub (không có dữ liệu): 4 test chạy, 43 bỏ qua, không lỗi.
- `update.py` chạy thật trong tmux `f1-download`: khoảng 7 s, cửa sổ tự đóng, không dự đoán lại khi đầu vào không đổi.
- Đã mở app và xem từng tab bằng trình duyệt.

## 3. Phát hiện và sự cố

- **FastF1 hỏi email F1 khi không tìm thấy lịch 2027.** Lần thử lấy lịch, FastF1 chuyển sang API của F1 rồi dừng chờ nhập email trong tmux. Tôi không nhập gì, đã đóng tiến trình thử đó, và tự xoá file đánh dấu `JOLPICA_2027_PROBE` mà chính lần thử đó tạo ra. `update.py` giờ chạy các bước tải không có stdin, nên tình huống này sẽ báo lỗi ngay thay vì treo.
- **Sửa downloader:** trước đây lịch trống được đánh dấu "done" và không bao giờ tải lại. Giờ lịch của mùa hiện tại hoặc mùa tới được tải lại mỗi ngày.
- **Sửa `run_in_tmux.sh`:** khi gọi không kèm tham số, script truyền vào một chuỗi rỗng.
- Ba điểm yếu từ Cổng 2: xem mục 5.

## 4. Quyết định của bạn (23/12)

Chạy cập nhật trên laptop; timer `f1-update` **đã bật** (30 phút một lần, qua tmux). GitHub Actions chỉ chạy test. Bước tiếp theo là sửa 3 điểm yếu (mục 5).

Phần dưới là các phương án đã đưa ra lúc đó, giữ lại để tham khảo.

**a) Cập nhật tự động chạy ở đâu?** Plan ghi là GitHub Actions. Nhưng từ FastF1 3.10, dữ liệu vòng chạy cần token F1TV, và token này hết hạn khoảng 4 ngày một lần.

| Cách | Ưu | Nhược |
|---|---|---|
| **A. Laptop chạy timer 30 phút** (đề xuất); GitHub Actions chỉ chạy test | Dùng dữ liệu và token sẵn có, không đưa thông tin đăng nhập lên GitHub | Laptop phải bật trong cuối tuần đua, và bạn đăng nhập lại F1TV khi được nhắc |
| B. GitHub Actions tự tải | Không cần bật laptop | Phải lưu token F1TV vào GitHub Secrets và tự thay khoảng 4 ngày một lần; cache dữ liệu trên Actions bị giới hạn dung lượng |

**b)** Bật timer `f1-update` ngay bây giờ không? Có cho timer tự `git push` dự đoán lên GitHub không (cần repo GitHub trước)?

**c) Đưa lên GitHub và Streamlit Cloud.** Các bước này bạn tự làm bằng tài khoản của mình:
1. Tạo repo.
2. Bảo tôi commit và push.
3. Deploy file `app/streamlit_app.py` lên Streamlit Community Cloud.
4. Gửi tôi link để tôi gắn vào README.

Nên chọn license (ví dụ MIT) trước khi để repo public.

## 5. Ba điểm yếu từ Cổng 2

Mọi lựa chọn đều dựa trên 2023–24; 2025–26 chỉ dùng để báo kết quả.

| Điểm yếu | Đo lại | Xử lý |
|---|---|---|
| Đoán người thắng sau phân hạng kém grid | 2025–26: grid đúng mà model sai 5 chặng, ngược lại 1. 2023–24: ngược hẳn, 1 so với 5. McNemar p = 0,22 ở cả hai | **Do nhiễu, không sửa.** Sửa sẽ chỉ là khớp theo nhiễu |
| Xác suất của người được đánh giá cao quá thận trọng | Chỉ có thật ở mốc sau phân hạng, cả hai giai đoạn thấp hơn thực tế khoảng 11 điểm. Trước cuối tuần thì hai giai đoạn lệch theo hai chiều ngược nhau | **Đã sửa một phần:** mô phỏng cho xe mạnh nhiễu ít hơn, σᵢ = σ·exp(−γ·zᵢ). Likelihood trên 2023–24 chọn γ = 0,1 cho mốc sau phân hạng, 0 cho hai mốc kia. Test: xác suất trung bình của người được đánh giá cao tăng từ 0,46 lên 0,48 (thực tế 0,57); log loss P(thắng) 0,0868 → 0,0856; top 10 0,463 → 0,461 |
| Đầu mùa luật mới | 2027 giữ luật 2026, và chỉ có 5 chặng 2022 để khớp | **Không sửa.** Không ảnh hưởng Bahrain 2027 |

γ = 0,3 sẽ khớp gần hết xác suất của người được đánh giá cao ở cả hai giai đoạn (test 0,56 so với 0,57). Nhưng tiêu chí đã chốt trên 2023–24 không chọn giá trị này, và chọn nó là đã dựa vào việc nhìn kết quả test. Kết quả mô phỏng cũ trước khi sửa được giữ ở `data/models/phase3_gate2/`.
