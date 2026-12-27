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

Chỉ chạy phép so sánh bốn thuật toán ở κ = 10⁶ và 10⁸ (đã nằm sẵn trong lệnh `run_all.py` ở trên), nối vào `results/ket_qua.csv` và giữ nguyên thời gian đo của các thí nghiệm khác:

```bash
python scripts/run_all.py --config config.yaml --chi-bo-sung
```

`python -m scripts.thi_nghiem_thao_anh --config config.yaml` là bản chạy riêng để kiểm tra, ghi vào `results/rieng_thao_anh/`, không ghi đè số liệu chính thức và không thuộc sản phẩm nộp.

## Sổ tay Jupyter

`Nhom05_DoAn.ipynb` chạy lại toàn bộ thí nghiệm và trình bày theo các bước của khung đồ án. Mở tệp tại thư mục gốc, chọn kernel của môi trường đã cài `requirements.txt`, rồi chọn Restart và Run All. Sổ tay lấy hạt giống từ `config.yaml`, chỉ đọc `results/` và không ghi đè thư mục này.

## Thời gian chạy đã đo

- `run_all.py`: 87,83 giây (dòng "Hoàn tất sau ..." ở cuối màn hình), CPU 12th Gen Intel Core i5-1240P, BLAS 1 luồng. Đo trước khi thêm phép so sánh ở κ = 10⁶ và 10⁸; phần này làm lệnh đầy đủ chạy lâu hơn.
- `pytest -q`: 2,30 giây.

## Thư viện dùng cho phần thuật toán

| Phương án | Nguồn cài đặt |
| :--- | :--- |
| Hạ gradient bước cố định | Tự cài, `src/thuat_toan.py` |
| Gia tốc Nesterov | Tự cài, `src/thuat_toan.py` |
| Gradient liên hợp | SciPy 1.18.1: `scipy.sparse.linalg.cg` (Bậc hai, Ridge); `scipy.optimize.minimize(method="CG")` (Logistic) |
| L-BFGS | SciPy 1.18.1: `scipy.optimize.minimize(method="L-BFGS-B")`, không ràng buộc biên |

Phiên bản đầy đủ của lần chạy chính nằm trong `results/env_info.json`. Phép so sánh ở κ = 10⁶ và 10⁸ được chạy bổ sung sau, trên Python 3.13 với cùng `requirements.txt`; báo cáo chỉ dùng số vòng và sai số của phần này, không so thời gian với lần chạy chính.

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

**Thí nghiệm nghịch ở κ rất lớn** (`results/so_sanh_kappa_lon.csv`, n = 80, `tol = 1e-6`, trung bình 5 hạt giống): CG ít vòng nhất nhưng sai số nghiệm lớn hơn Nesterov và L-BFGS.

| Thuật toán | Số vòng, κ = 10⁶ | Sai số, κ = 10⁶ | Số vòng, κ = 10⁸ | Sai số, κ = 10⁸ |
| :--- | ---: | ---: | ---: | ---: |
| CG | 319,4 | 3,24% | 261,8 | 47,9% |
| L-BFGS | 2170,2 | 1,53% | 3850,0 | 35,6% |
| Nesterov (biết đúng μ) | 5225,2 | 0,59% | 31641,2 | 4,06% |
| Hạ gradient (chạm trần, chưa hội tụ) | 60000 | 48,0% | 60000 | 80,4% |

## Tính tái lập

Hai lần chạy cùng cấu hình cho `ket_qua.csv` giống nhau ở mọi cột, trừ `thoi_gian_s` và `bo_nho_byte`.
Thời gian phụ thuộc tải của máy nên được báo cáo kèm khoảng tin cậy trên 5 hạt giống.

## Hạn chế đã biết

- Hạ gradient chạm trần 60000 vòng, chưa hội tụ, ở Ridge lệch thang 40, Logistic λ = 0,01 và phép so sánh ở κ = 10⁶, 10⁸. Các lượt ở Ridge và Logistic được lọc khỏi hồi quy độ dốc; phép so sánh ở κ lớn không dùng trong hồi quy.
- Khoảng tin cậy chỉ dựa trên 5 hạt giống. Khoảng Student-t cần giả định gần chuẩn; khoảng bootstrap với 5 mẫu thường quá hẹp.
- Thời gian của CG phi tuyến trên Logistic gồm thêm một lần tính gradient mỗi vòng để kiểm tra tiêu chuẩn dừng chung.
- Độ dốc thời gian theo n chỉ dựa trên 4 kích cỡ, từ 100 đến 800. Ở n nhỏ, chi phí thông dịch Python làm độ dốc thấp hơn bậc 2.
