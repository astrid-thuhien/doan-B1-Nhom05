
"""Bộ kiểm thử tự động phần code của Nguyễn Thảo Anh (24110001) — Đề tài B1, Nhóm 05.

Bao gồm 3 nhóm kiểm thử theo checklist C20–C22:
- C20: Tính xác định theo seed, phổ trị riêng và đối chứng SVD của Ridge (src/bai_toan.py).
- C21: Khớp tính tay GD (Slide Bài 6), CG (Slide Bài 7), tính chất kappa=1, phân kỳ cố ý
  và định tuyến Linear CG / Nonlinear CG (src/thuat_toan.py).
- C22: Hồi quy log-log (có lọc hội tụ) và tách nguồn sai số không phát sinh cảnh báo
  (src/do_dac.py).

Đặt tệp vào `tests/test_thao_anh.py` và chạy `python -m pytest -q` tại thư mục gốc đồ án.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.bai_toan import (
    BaiToan,
    tao_bac_hai_gom_cum,
    tao_bac_hai_trai_deu,
    tao_bac_hai_tuy_chinh,
    tao_ridge_lech_thang,
)
from src.do_dac import (
    hoi_quy_log_log,
    hoi_quy_log_log_co_loc,
    tach_nguon_sai_so,
)
from src.thuat_toan import (
    KetQua,
    chay_gd_co_dinh,
    chay_linear_cg,
    chay_nonlinear_cg,
    chay_thuat_toan,
)


# ============================================================
# [C20] Kiểm thử tính xác định theo seed, phổ trị riêng & Ridge SVD
# ============================================================


def test_cung_seed_tai_lap_bac_hai_va_ridge():
    """Cùng seed sinh dữ liệu giống hệt nhau; khác seed cho dữ liệu khác nhau."""
    # 1. Bậc hai phổ trải đều (xoay trục)
    d1 = tao_bac_hai_trai_deu(n=20, kappa=50.0, seed=42, xoay_truc=True)
    d2 = tao_bac_hai_trai_deu(n=20, kappa=50.0, seed=42, xoay_truc=True)
    d3 = tao_bac_hai_trai_deu(n=20, kappa=50.0, seed=43, xoay_truc=True)

    np.testing.assert_array_equal(d1.A, d2.A)
    np.testing.assert_array_equal(d1.b, d2.b)
    np.testing.assert_array_equal(d1.x0, d2.x0)
    np.testing.assert_array_equal(d1.x_star, d2.x_star)
    np.testing.assert_array_equal(d1.x_solve, d2.x_solve)
    assert not np.allclose(d1.b, d3.b)

    # Bản xoay trục và bản đường chéo cùng seed phải dùng chung x_star và x0
    d_diag = tao_bac_hai_trai_deu(n=20, kappa=50.0, seed=42, xoay_truc=False)
    np.testing.assert_array_equal(d1.x_star, d_diag.x_star)
    np.testing.assert_array_equal(d1.x0, d_diag.x0)
    assert d_diag.A is None

    # 2. Bậc hai phổ gom cụm
    c1 = tao_bac_hai_gom_cum(n=25, kappa=1e4, seed=7, so_tri_rieng_lon=5)
    c2 = tao_bac_hai_gom_cum(n=25, kappa=1e4, seed=7, so_tri_rieng_lon=5)
    np.testing.assert_array_equal(c1.A, c2.A)
    np.testing.assert_array_equal(c1.b, c2.b)

    # 3. Hồi quy Ridge lệch thang
    r1 = tao_ridge_lech_thang(n=20, seed=11, do_lech_thang=15.0, lam=1.0)
    r2 = tao_ridge_lech_thang(n=20, seed=11, do_lech_thang=15.0, lam=1.0)
    r3 = tao_ridge_lech_thang(n=20, seed=12, do_lech_thang=15.0, lam=1.0)

    np.testing.assert_array_equal(r1.b, r2.b)
    np.testing.assert_array_equal(r1.x_star, r2.x_star)
    np.testing.assert_array_equal(r1.x_solve, r2.x_solve)
    assert r1.kappa == r2.kappa
    assert not np.allclose(r1.x_star, r3.x_star)


def test_pho_tri_rieng_bac_hai():
    """Số điều kiện thực đo của ma trận A khớp mục tiêu cho cả trải đều và gom cụm."""
    bt_deu = tao_bac_hai_trai_deu(n=30, kappa=1e3, seed=0)
    np.testing.assert_allclose(np.linalg.cond(bt_deu.A), 1e3, rtol=1e-9)

    bt_cum = tao_bac_hai_gom_cum(n=30, kappa=1e4, seed=7, so_tri_rieng_lon=5, do_nhieu_cum=0.05)
    eigs = np.linalg.eigvalsh(bt_cum.A)
    np.testing.assert_allclose(eigs[0], 1.0, atol=1e-10)
    np.testing.assert_allclose(eigs[-1], 1e4, rtol=1e-9)
    # 25 trị riêng đầu nằm trong cụm [1, 1.05]
    assert np.all(eigs[:25] <= 1.05 + 1e-10)

    # Trường hợp biên kappa = 1.0 không bị nhiễu cụm đẩy vượt 1.0
    bt_cum_1 = tao_bac_hai_gom_cum(n=10, kappa=1.0, seed=3, so_tri_rieng_lon=3)
    np.testing.assert_allclose(bt_cum_1.kappa, 1.0, atol=1e-12)


def test_ridge_doi_chung_svd_va_gradient():
    """Gradient tại nghiệm đối chứng SVD w_svd gần 0; matvec và sai phân hữu hạn khớp."""
    bt = tao_ridge_lech_thang(n=20, seed=1, do_lech_thang=15.0, lam=1.0)
    grad_svd = float(np.linalg.norm(bt.grad(bt.x_star)))
    assert grad_svd < 1e-10

    # Kiểm tra tính nhất quán giữa matvec(v) và grad(v) - grad(0) (Hessian tuyến tính)
    rng = np.random.default_rng(0)
    v = rng.standard_normal(bt.kich_co)
    np.testing.assert_allclose(bt.matvec(v), bt.grad(v) - bt.grad(np.zeros(bt.kich_co)), rtol=1e-11, atol=1e-11)

    # Kiểm tra gradient bằng sai phân hữu hạn trung tâm
    w = rng.standard_normal(bt.kich_co) / 10.0
    d = rng.standard_normal(bt.kich_co)
    d /= np.linalg.norm(d)
    eps = 1e-6
    fd = (bt.f(w + eps * d) - bt.f(w - eps * d)) / (2.0 * eps)
    an = float(bt.grad(w) @ d)
    np.testing.assert_allclose(an, fd, rtol=1e-6, atol=1e-7)

    # Tăng độ lệch thang làm tăng rõ rệt số điều kiện Hessian
    bt_thap = tao_ridge_lech_thang(n=20, seed=1, do_lech_thang=1.0, lam=1.0)
    assert bt.kappa > bt_thap.kappa


# ============================================================
# [C21] Kiểm thử tính tay GD & CG, tính chất toán học & phân kỳ cố ý
# ============================================================


def test_gd_mot_buoc_khop_tinh_tay_slide_bai_6():
    """Slide Bài 6: f(x)=0.5*x1^2+2.5*x2^2, x0=(5,1), alpha=0.2 -> x1=(4,0)."""
    bt = tao_bac_hai_tuy_chinh(
        A=np.diag([1.0, 5.0]),
        b=np.zeros(2),
        x0=np.array([5.0, 1.0]),
        ten="slide_bai_6",
    )
    np.testing.assert_allclose(bt.grad(bt.x0), np.array([5.0, 5.0]), atol=1e-12)

    kq = chay_gd_co_dinh(bt, tol=1e-12, max_iter=1, params={"alpha_ghi_de": 0.2})
    assert kq.so_vong_lap == 1
    np.testing.assert_allclose(kq.x, np.array([4.0, 0.0]), atol=1e-12)


def test_cg_hai_buoc_khop_tinh_tay_slide_bai_7():
    """Slide Bài 7: A=[[4,1],[1,3]], b=(1,2), x0=(0,0) -> (1/11, 7/11) sau tối đa 2 bước."""
    bt = tao_bac_hai_tuy_chinh(
        A=np.array([[4.0, 1.0], [1.0, 3.0]]),
        b=np.array([1.0, 2.0]),
        x0=np.zeros(2),
        ten="slide_bai_7",
    )
    kq = chay_linear_cg(bt, tol=1e-12, max_iter=10, ghi_lich_su=True)
    assert kq.hoi_tu
    assert kq.so_vong_lap <= 2
    np.testing.assert_allclose(kq.x, np.array([1.0 / 11.0, 7.0 / 11.0]), atol=1e-12)
    assert kq.lich_su_grad is not None and len(kq.lich_su_grad) == kq.so_vong_lap + 1

    # Kiểm chứng thêm ví dụ đường chéo A=diag(1, 5), x0=(5, 1) -> (0, 0) sau 2 bước
    bt_diag = tao_bac_hai_tuy_chinh(
        A=np.diag([1.0, 5.0]),
        b=np.zeros(2),
        x0=np.array([5.0, 1.0]),
    )
    kq_diag = chay_linear_cg(bt_diag, tol=1e-12, max_iter=10)
    assert kq_diag.hoi_tu and kq_diag.so_vong_lap <= 2
    np.testing.assert_allclose(kq_diag.x, np.zeros(2), atol=1e-12)


def test_tinh_chat_kappa_bang_1_va_chuan_dung():
    """Khi kappa = 1 (A = I), GD với bước 1/L=1 và CG đều về x_star sau đúng 1 bước."""
    bt = tao_bac_hai_trai_deu(n=15, kappa=1.0, seed=7)
    kq_gd = chay_gd_co_dinh(bt, tol=1e-12, max_iter=10, params={"gd_che_do_buoc": "1_tren_L"})
    kq_cg = chay_linear_cg(bt, tol=1e-12, max_iter=10)

    assert kq_gd.hoi_tu and kq_gd.so_vong_lap == 1
    assert kq_cg.hoi_tu and kq_cg.so_vong_lap == 1
    np.testing.assert_allclose(kq_gd.x, bt.x_star, atol=1e-12)
    np.testing.assert_allclose(kq_cg.x, bt.x_star, atol=1e-12)

    # Kiểm tra dịch biến CG tuân thủ ||grad(x_k)||_2 / ||grad(x_0)||_2 <= tol
    bt_k = tao_bac_hai_trai_deu(n=30, kappa=100.0, seed=2)
    tol = 1e-6
    kq_k = chay_thuat_toan("cg", bt_k, tol=tol, max_iter=500)
    assert kq_k.hoi_tu
    assert kq_k.grad_norm_cuoi <= tol * 1.05
    assert "bien_the=linear_cg" in kq_k.ghi_chu_them

    # Trường hợp biên max_iter = 0
    kq_zero = chay_linear_cg(bt_k, tol=tol, max_iter=0)
    assert not kq_zero.hoi_tu and kq_zero.so_vong_lap == 0


def test_gd_phan_ky_khi_buoc_vuot_nguong_2_tren_L():
    """Kiểm thử bắt lỗi cố ý: đặt alpha = 0.5 > 2/L = 0.4 trên A=diag(1, 5) phải phân kỳ."""
    bt = tao_bac_hai_tuy_chinh(
        A=np.diag([1.0, 5.0]),
        b=np.zeros(2),
        x0=np.array([5.0, 1.0]),
    )
    kq = chay_gd_co_dinh(bt, tol=1e-8, max_iter=2000, params={"alpha_ghi_de": 0.5})
    assert not kq.hoi_tu
    assert kq.grad_norm_cuoi > 1.0


def test_nonlinear_cg_dinh_tuyen_logistic_l2():
    """Khi matvec=None (Logistic L2), chay_thuat_toan('cg', ...) tự chuyển sang Nonlinear CG."""
    rng = np.random.default_rng(123)
    m, n = 150, 12
    X = rng.standard_normal((m, n))
    w_true = rng.standard_normal(n)
    y = (rng.random(m) < 1.0 / (1.0 + np.exp(-X @ w_true))).astype(np.float64)
    lam = 0.1

    def f_log(w: np.ndarray) -> float:
        z = X @ w
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * (w @ w))

    def g_log(w: np.ndarray) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -500.0, 500.0)))
        return (X.T @ (p - y)) / m + lam * w

    bt_log = BaiToan(
        ten="logistic_l2",
        kich_co=n,
        f=f_log,
        grad=g_log,
        x0=np.zeros(n),
        x_star=np.zeros(n),
        L=float(0.25 * (np.linalg.svd(X, compute_uv=False)[0] ** 2) / m + lam),
        mu=lam,
        kappa=1.0,
        bo_nho_bai_toan_byte=int(X.nbytes + y.nbytes),
        matvec=None,
    )
    tol = 1e-6
    kq = chay_thuat_toan("cg", bt_log, tol=tol, max_iter=500, ghi_lich_su=True)
    assert kq.hoi_tu
    assert kq.grad_norm_cuoi <= tol * 1.05
    assert "bien_the=nonlinear_cg" in kq.ghi_chu_them
    assert kq.lich_su_grad is not None and len(kq.lich_su_grad) >= 2

    # Kiểm tra trực tiếp trường hợp biên max_iter = 0
    kq0 = chay_nonlinear_cg(bt_log, tol=tol, max_iter=0)
    assert not kq0.hoi_tu and kq0.so_vong_lap == 0


# ============================================================
# [C22] Kiểm thử hồi quy log-log & tách nguồn sai số
# ============================================================


def test_hoi_quy_log_log_va_loc_hoi_tu():
    """Hồi quy chính xác hàm lũy thừa, đường phẳng, lọc giá trị xấu và điểm chạm trần."""
    # y = 3 * x^0.5
    reg = hoi_quy_log_log([10, 100, 1000], [3 * 10**0.5, 3 * 100**0.5, 3 * 1000**0.5])
    np.testing.assert_allclose(reg["do_doc"], 0.5, atol=1e-12)
    np.testing.assert_allclose(reg["he_so_chan"], np.log10(3.0), atol=1e-12)
    np.testing.assert_allclose(reg["r2"], 1.0, atol=1e-12)
    assert reg["sai_so_chuan_doc"] == 0.0
    assert reg["so_diem"] == 3

    # Đường nằm ngang hoàn toàn (ví dụ CG gom cụm không tăng theo kappa)
    reg_const = hoi_quy_log_log([10, 100, 1000], [5, 5, 5])
    assert reg_const["do_doc"] == 0.0
    assert reg_const["r2"] == 1.0
    assert reg_const["sai_so_chuan_doc"] == 0.0

    # Lọc <= 0 và NaN/inf không gây cảnh báo RuntimeWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        reg_filt = hoi_quy_log_log(
            [0, -5, 10, 100, 1000, np.nan, np.inf],
            [1, 2, 10, 100, 1000, 10000, 100000],
        )
    assert reg_filt["so_diem"] == 3
    np.testing.assert_allclose(reg_filt["do_doc"], 1.0, atol=1e-12)

    # Không đủ 2 giá trị x phân biệt -> trả NaN an toàn
    reg_few = hoi_quy_log_log([10, 10], [5, 8])
    assert np.isnan(reg_few["do_doc"])
    assert reg_few["so_diem"] == 2

    # Lọc bỏ điểm chạm trần max_iter
    reg_loc = hoi_quy_log_log_co_loc(
        [10, 100, 1000, 10000],
        [10, 100, 1000, 2000],
        [True, True, True, False],
    )
    np.testing.assert_allclose(reg_loc["do_doc"], 1.0, atol=1e-12)
    assert reg_loc["ty_le_hoi_tu"] == pytest.approx(0.75)
    assert reg_loc["so_diem_bi_loc"] == 1


def test_tach_nguon_sai_so_va_bat_loi_co_y():
    """Kiểm chứng tách sai số khi đúng nghiệm, bơm lỗi cố ý, x_solve=None và phân kỳ."""
    bt = tao_bac_hai_trai_deu(n=15, kappa=100.0, seed=0)

    # 1. Đúng tại x_star: sai_so_tong = 0, sai_so_toi_uu == sai_so_lam_tron
    kq_chuan = KetQua(
        x=bt.x_star.copy(),
        so_vong_lap=0,
        hoi_tu=True,
        grad_norm_cuoi=0.0,
        f_cuoi=bt.f(bt.x_star),
    )
    ss_chuan = tach_nguon_sai_so(bt, kq_chuan)
    assert ss_chuan["sai_so_tong"] == 0.0
    np.testing.assert_allclose(ss_chuan["sai_so_toi_uu"], ss_chuan["sai_so_lam_tron"], atol=1e-15)
    np.testing.assert_allclose(
        ss_chuan["san_lam_tron_ly_thuyet"],
        bt.kappa * np.finfo(np.float64).eps,
        rtol=1e-12,
    )

    # 2. Cố ý bơm sai lệch lớn vào nghiệm (test phát hiện lỗi đo sai số cho T1)
    kq_sai = KetQua(
        x=bt.x_star + 0.5,
        so_vong_lap=1,
        hoi_tu=False,
        grad_norm_cuoi=1.0,
        f_cuoi=bt.f(bt.x_star + 0.5),
    )
    ss_sai = tach_nguon_sai_so(bt, kq_sai)
    assert ss_sai["sai_so_tong"] > 0.1
    assert ss_sai["sai_so_toi_uu"] > 0.1

    # 3. Xử lý x_solve=None, b=None, x_star=0 và phân kỳ (inf/nan) không báo RuntimeWarning
    bt_none = BaiToan(
        ten="logistic_l2",
        kich_co=2,
        f=lambda x: float(0.5 * (x @ x)),
        grad=lambda x: x,
        x0=np.array([2.0, 0.0]),
        x_star=np.zeros(2),
        L=1.0,
        mu=1.0,
        kappa=1.0,
        bo_nho_bai_toan_byte=16,
        matvec=None,
        A=None,
        b=None,
        x_solve=None,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ss_none = tach_nguon_sai_so(
            bt_none,
            KetQua(x=np.array([1.0, 0.0]), so_vong_lap=1, hoi_tu=False, grad_norm_cuoi=0.5, f_cuoi=0.5),
        )
        ss_inf = tach_nguon_sai_so(
            bt,
            KetQua(x=np.full(bt.kich_co, np.inf), so_vong_lap=5, hoi_tu=False, grad_norm_cuoi=np.inf, f_cuoi=np.inf),
        )
        ss_nan = tach_nguon_sai_so(
            bt,
            KetQua(x=np.full(bt.kich_co, np.nan), so_vong_lap=5, hoi_tu=False, grad_norm_cuoi=np.nan, f_cuoi=np.nan),
        )

    assert np.isnan(ss_none["sai_so_lam_tron"]) and np.isnan(ss_none["sai_so_toi_uu"])
    assert ss_none["phan_du_tuong_doi"] == pytest.approx(0.5)
    assert np.isinf(ss_inf["sai_so_tong"]) and np.isinf(ss_inf["sai_so_toi_uu"])
    assert np.isnan(ss_nan["sai_so_tong"]) and np.isnan(ss_nan["sai_so_toi_uu"])

def test_sai_so_tong_khop_tinh_tay():
    """x*=(3,4), x_hat=(3.3,4.4): ||x_hat-x*||/||x*|| = 0.5/5 = 0.1."""
    bt = tao_bac_hai_tuy_chinh(np.eye(2), np.array([3.0, 4.0]))
    kq = KetQua(x=np.array([3.3, 4.4]), so_vong_lap=1, hoi_tu=False,
                grad_norm_cuoi=0.1, f_cuoi=0.0)
    assert tach_nguon_sai_so(bt, kq)["sai_so_tong"] == pytest.approx(0.1, rel=1e-12)
