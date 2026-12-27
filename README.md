# Đồ án Cuối kỳ — Phương pháp số cho Khoa học Dữ liệu (HCMUS)

- **Mã đề tài:** B1 — Số điều kiện quyết định điều gì (Hướng B)
- **Nhóm:** Nhóm 05
- **Thành viên & Phương án phụ trách:**
  - **Nguyễn Thảo Anh (24110001):** Hạ gradient bước cố định tự cài và Gradient liên hợp từ thư viện; dựng hàm bậc hai và hồi quy Ridge đối chứng bằng SVD, thí nghiệm nghịch.
  - **Nguyễn Thị Thu Hiền (24110016):** Gia tốc Nesterov tự cài và L-BFGS từ thư viện; dựng hồi quy Logistic L2 đối chứng bằng Newton, đo chi phí và định lượng bất định; tổng hợp sổ tay Jupyter, chạy lần cuối lấy số liệu, ghép và định dạng báo cáo.

## Cài đặt và chạy lại toàn bộ

Cần Python 3.12 trở lên. Chạy tại thư mục gốc đồ án:

```bash
pip install -r requirements.txt
python scripts/run_all.py --config config.yaml
pytest -q
```

## Sổ tay Jupyter

`Nhom05_DoAn.ipynb` chạy lại toàn bộ thí nghiệm và trình bày theo các bước của khung đồ án. Mở tệp tại thư mục gốc, chọn kernel của môi trường đã cài `requirements.txt`, rồi chọn Restart và Run All. Sổ tay lấy hạt giống từ `config.yaml`, chỉ đọc `results/` và không ghi đè thư mục này.

## Thời gian chạy đã đo

- `run_all.py`: 87,83 giây (dòng "Hoàn tất sau ..." ở cuối màn hình), CPU 12th Gen Intel Core i5-1240P, BLAS 1 luồng.
- `pytest -q`: 2,30 giây.

## Thư viện dùng cho phần thuật toán

| Phương án | Nguồn cài đặt |
| :--- | :--- |
| Hạ gradient bước cố định | Tự cài, `src/thuat_toan.py` |
| Gia tốc Nesterov | Tự cài, `src/thuat_toan.py` |
| Gradient liên hợp | SciPy 1.18.1: `scipy.sparse.linalg.cg` (Bậc hai, Ridge); `scipy.optimize.minimize(method="CG")` (Logistic) |
| L-BFGS | SciPy 1.18.1: `scipy.optimize.minimize(method="L-BFGS-B")`, không ràng buộc biên |

Phiên bản đầy đủ của lần chạy gần nhất nằm trong `results/env_info.json`.

Mọi thuật toán dùng chung một tiêu chuẩn dừng: `||g_k||_2 <= tol * ||g_0||_2`, `tol = 1e-6`.

## Kết quả chính

**Kết quả chính của nhóm là đồ thị `results/hinh_vong_lap_theo_kappa.png`** (Hình 2 trong báo cáo): số vòng lặp theo κ.

![Kết quả chính: số vòng lặp theo κ](results/hinh_vong_lap_theo_kappa.png)

Bảng dưới đây ghi độ dốc đọc từ đồ thị này. Độ dốc của số vòng lặp theo κ trên thang log-log, bài toán bậc hai phổ trải đều
(`results/do_phuc_tap.csv`, dòng `vong_lap_theo_kappa`):

| Thuật toán | Lý thuyết | Đo được |
| :--- | :--- | :--- |
| Hạ gradient | 1 | 0,886 |
| Nesterov | 0,5 | 0,453 |
| CG | 0,5 (cận trên) | 0,300 |
| L-BFGS | không có bậc lý thuyết theo κ | 0,426 |

## Tính tái lập

Hai lần chạy cùng cấu hình cho `ket_qua.csv` giống nhau ở mọi cột, trừ `thoi_gian_s` và `bo_nho_byte`.
Thời gian phụ thuộc tải của máy nên được báo cáo kèm khoảng tin cậy trên 5 hạt giống.

## Hạn chế đã biết

- Hạ gradient chạm trần 60000 vòng, chưa hội tụ, ở Ridge lệch thang 40 và Logistic λ = 0,01. Các lượt này được lọc khỏi hồi quy độ dốc.
- Khoảng tin cậy chỉ dựa trên 5 hạt giống. Khoảng Student-t cần giả định gần chuẩn; khoảng bootstrap với 5 mẫu thường quá hẹp.
- Thời gian của CG phi tuyến trên Logistic gồm thêm một lần tính gradient mỗi vòng để kiểm tra tiêu chuẩn dừng chung.
- Độ dốc thời gian theo n chỉ dựa trên 4 kích cỡ, từ 100 đến 800. Ở n nhỏ, chi phí thông dịch Python làm độ dốc thấp hơn bậc 2.
