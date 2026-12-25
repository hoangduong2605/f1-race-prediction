# Thử nghiệm: đặc trưng nguy cơ phạt PU (25/12/2026)

**Kết luận: không giữ.** Model và dữ liệu đã được trả về đúng trạng thái trước thử nghiệm.
Chỉ giữ lại phần đọc tài liệu FIA để dùng sau này.

## Đã làm

- **Tải về:** 448 tài liệu PU của FIA, 2019–2026, chạy trong tmux với độ trễ 10 giây theo
  robots.txt: "PU elements used per driver up to now", "New PU elements for this
  Event/Competition" và "Power Unit Information".
- **Bộ đọc** (`src/f1pred/sources/fia.py`, hàm `parse_pu_usage`, `parse_pu_new`, `pu_tables`):
  - Bảng số bộ phận đã dùng: đọc theo vị trí cột trên trang.
  - Tài liệu bộ phận mới: đọc người thay bộ phận, số đã dùng trước đó và giới hạn mùa.
  - Danh sách quyết định phạt PU: lấy từ tên tài liệu trong index, không cần tải PDF.
- **Giới hạn mỗi mùa:** lấy từ chính tài liệu FIA. Mọi tài liệu ghi cùng một con số, lưu ở
  `src/f1pred/static/pu_limits.csv`.

| Năm | ICE | TC | MGU-H | MGU-K | ES | CE | EXH | ANC |
|---|---|---|---|---|---|---|---|---|
| 2019 | 3 | 3 | 3 | 2 | 2 | 2 | – | – |
| 2020 | 3 | 3 | 3 | 3 | 2 | 2 | – | – |
| 2021–22 | 3 | 3 | 3 | 3 | 2 | 2 | 8 | – |
| 2023–25 | 4 | 4 | 4 | 4 | 2 | 2 | 8 | – |
| 2026 | 4 | 4 | – | 3 | 3 | 3 | 4 | 6 |

- **Thời điểm công bố:**
  - Bảng "đã dùng" ra trước mốc "trước cuối tuần" và tính đến trước chặng đang xét.
  - Tài liệu "bộ phận mới" thường ra trong ngày thứ Sáu. Nó có trước mốc "sau chạy thử" ở
    59% số chặng; năm 2021–22 chỉ ở 27–36%.
- **Độ chính xác của bộ đọc**, so với quyết định phạt thật 2020–26:
  - Án phạt nào bộ đọc suy ra cũng khớp với một quyết định thật (không báo nhầm).
  - Các án bị bỏ sót chủ yếu là thay bộ phận sau phân hạng hoặc trong parc fermé. Mốc
    "sau phân hạng" vốn đã thấy các án này qua grid chính thức.

## Đặc trưng đã thử

| Mốc | Đặc trưng |
|---|---|
| Trước cuối tuần, sau chạy thử | `pu_at_limit_n`: số loại bộ phận đã chạm giới hạn |
| | `pu_over_n`: số bộ phận đã vượt giới hạn |
| | `pu_wear`: mức dùng so với tiến độ mùa |
| Sau chạy thử | `pu_new_n`: số bộ phận mới ở chặng này |
| | `pu_pen_est`: số bậc phạt ước tính, 10 cho lần vượt đầu tiên, 5 cho mỗi lần sau |
| Mọi mốc | `pu_infr_known`: đã có quyết định phạt PU |

## Kết quả walk-forward

Siêu tham số giữ nguyên, so từng chặng, CI bootstrap 95%:

| Mốc | Tập | Spearman cũ → mới | Log-loss người thắng cũ → mới |
|---|---|---|---|
| Trước cuối tuần | Kiểm định 2023–24 | 0,641 → 0,641 | 1,417 → 1,447 |
| Sau chạy thử | Kiểm định 2023–24 | 0,648 → 0,648 | 1,451 → 1,446 |
| Sau phân hạng | Kiểm định 2023–24 | 0,714 → 0,715 | 1,217 → 1,226 |
| Trước cuối tuần | Test 2025–26 | 0,608 → 0,605 | 1,696 → 1,673 |
| Sau chạy thử | Test 2025–26 | 0,638 → 0,643 | 1,676 → 1,722 |
| Sau phân hạng | Test 2025–26 | 0,695 → 0,695 | 1,067 → 1,097 |

- Không có chênh lệch Spearman nào khác 0 có ý nghĩa thống kê.
- Log-loss thay đổi chủ yếu vì tham số nhiễu Monte Carlo được ước lượng lại.
- Ở 16 chặng 2023–26 có án phạt biết trước tại mốc sau chạy thử, vị trí dự đoán trung bình
  của 29 tay đua bị phạt không đổi (11,34). Model gần như bỏ qua đặc trưng này.

## Vì sao không có ích

- **Án phạt hiếm:** khoảng 25 ca biết trước tại mốc sau chạy thử trong cả dữ liệu, quá ít
  để model cây học được.
- **Người bị phạt vốn ở cuối hoặc đủ mạnh để vượt lên:** model cũ đã đoán họ khá đúng (sai
  trung bình 2,1 bậc).
- **Mốc sau phân hạng đã có grid chính thức** (gồm mọi án phạt).

## Còn giữ lại để dùng sau

- `scripts/download_fia.py --kind pu`
- Bộ đọc trong `fia.py`
- `static/pu_limits.csv`
- Bảng đã đọc (không commit): `data/raw/fia/parsed/fia_pu_*.parquet`
- Model cũ trước thử nghiệm (không commit): `data/raw/backup_pre_pu/`

Có thể dùng các bảng này cho tab "Race context" của app, chẳng hạn hiện ai sắp bị phạt,
mà không đưa vào model.
