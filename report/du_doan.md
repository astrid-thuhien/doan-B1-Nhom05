# Dự đoán trước khi chạy (Đề tài B1: Số điều kiện quyết định điều gì)

Ngày ghi: 17/12/2026. Chưa chạy thí nghiệm nào. Các con số dưới đây là dự đoán từ lý thuyết.

## Thiết lập giả định
- Số chiều `n = 100`, `κ` từ `10` đến `10^4`, `float64`, xuất phát từ `x0 = 0`.
- Dừng khi `||grad f(x_k)|| / ||grad f(x_0)|| <= 1e-8`.
- GD: bước cố định `1/L`. Nesterov: bước `1/L`, momentum `(sqrt(κ) - 1) / (sqrt(κ) + 1)`.
- L-BFGS: lưu `m = 10` cặp vector.

## D1. Thứ hạng ở κ = 10^4, phổ rải đều theo log
- Số vòng lặp, ít đến nhiều: **CG < L-BFGS < Nesterov < GD**.
- Cỡ số vòng: CG vài trăm; L-BFGS vài trăm đến một nghìn; Nesterov vài nghìn; GD khoảng `10^4` đến `10^5`.
- Thời gian, nhanh đến chậm: **CG < Nesterov < L-BFGS < GD**.
- Vì: L-BFGS tốn thêm chi phí cập nhật và tìm theo đường ở mỗi vòng.

## D2. Khi κ tăng 100 lần
| Thuật toán | Số vòng tăng | Lý do |
| :--- | :--- | :--- |
| GD | Gần 100 lần | Số vòng tỉ lệ với κ |
| Nesterov | Khoảng 10 lần | Số vòng tỉ lệ với căn bậc hai của κ |
| CG | Không quá 10 lần | Các hướng tìm kiếm liên hợp theo A, ít lặp lại công việc cũ |
| L-BFGS | Khoảng 10 lần hoặc ít hơn | Xấp xỉ được một phần độ cong, nhưng bộ nhớ có hạn |

## D3. Phổ trị riêng gom 3 cụm hẹp, cùng κ
- CG đổi nhiều nhất: số vòng giảm còn vài chục hoặc ít hơn.
- L-BFGS cũng nhanh lên, ít hơn CG.
- GD và Nesterov gần như không đổi bậc độ lớn, vì tốc độ chủ yếu do trị riêng lớn nhất và nhỏ nhất quyết định.

## D4. Chênh lệch thang đo giữa các đặc trưng (Ridge, Logistic)
- Tỉ số độ lệch chuẩn tăng `s` lần thì `κ` tăng cỡ `s^2` (khi `λ` còn nhỏ).
- GD chậm đi rõ nhất; L-BFGS và CG chịu tốt hơn.

## D5. Tương quan giữa các đặc trưng
- Tương quan càng gần 1 thì `κ` càng lớn, mọi thuật toán cần nhiều vòng hơn, GD bị nặng nhất.

## D6. Mức chính quy hóa λ
- Tăng `λ` làm `κ` giảm, khoảng cách giữa các thuật toán thu hẹp.
- Khi `κ` nhỏ (khoảng 10), GD đơn giản có thể không chậm hơn L-BFGS về thời gian.

## D7. Hồi quy Logistic
- Hàm không phải bậc hai nên CG mất lợi thế; dự đoán L-BFGS cần ít vòng hơn CG phi tuyến.