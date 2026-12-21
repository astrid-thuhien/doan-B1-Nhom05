# Đồ án Cuối kỳ — Phương pháp số cho Khoa học Dữ liệu (HCMUS)

- **Mã đề tài:** B1 — Số điều kiện quyết định điều gì (Hướng B)
- **Nhóm:** Nhóm 05
- **Thành viên & Phương án phụ trách:**
  - **Nguyễn Thảo Anh (24110001):** Hạ gradient bước cố định tự cài và Gradient liên hợp từ thư viện; dựng hàm bậc hai và hồi quy Ridge đối chứng bằng SVD, thí nghiệm nghịch.
  - **Nguyễn Thị Thu Hiền (24110016):** Gia tốc Nesterov tự cài và L-BFGS từ thư viện; dựng hồi quy Logistic L2 đối chứng bằng Newton, đo chi phí và định lượng bất định.

## Cài đặt và chạy lại toàn bộ
```bash
pip install -r requirements.txt
python scripts/run_all.py --config config.yaml
pytest -q