# Dữ liệu

Đồ án không dùng tập dữ liệu ngoài và không tải gì từ mạng. Toàn bộ dữ liệu được sinh
trong `src/bai_toan.py` từ hạt giống ở `config.yaml` (`chay_chung.seeds`).

| Bài toán | Hàm sinh | Đặc tính điều khiển được | Đối chứng |
| :--- | :--- | :--- | :--- |
| Bậc hai, phổ trải đều | `tao_bac_hai_trai_deu` | κ đặt trực tiếp qua trị riêng | `x_star` chọn trước, `b = A x_star` |
| Bậc hai, phổ gom cụm | `tao_bac_hai_gom_cum` | κ và số trị riêng lớn | `x_star` chọn trước, `b = A x_star` |
| Ridge lệch thang | `tao_ridge_lech_thang` | Tương quan `rho`, độ lệch thang, λ | Bình phương tối thiểu bằng SVD trên hệ mở rộng |
| Logistic L2 | `tao_logistic_l2` | Tương quan `rho`, độ lệch thang, λ | Newton float64, `newton_tol = 1e-12` |

Cùng hạt giống và cùng tham số thì sinh ra cùng dữ liệu; `tests/` có kiểm thử cho điều này.

## Giấy phép

Dữ liệu do nhóm tự sinh, không dùng dữ liệu hay mô hình của bên thứ ba, nên không có ràng buộc giấy phép.