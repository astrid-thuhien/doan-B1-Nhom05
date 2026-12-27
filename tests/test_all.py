"""Kiểm thử phần của Nguyễn Thị Thu Hiền (24110016) — Đề tài B1, Nhóm 05.

Gồm: Logistic L2 (đối chứng Newton), Nesterov, L-BFGS, đo thời gian/bộ nhớ, khoảng tin cậy.
Chạy tại thư mục gốc đồ án: pytest -q
"""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from src.bai_toan import tao_bac_hai_trai_deu, tao_bac_hai_tuy_chinh, tao_logistic_l2
from src.do_dac import (
    do_thoi_gian_va_bo_nho,
    khoang_tin_cay_bootstrap,
    khoang_tin_cay_t,
    luu_thong_tin_moi_truong,
)
from src.thuat_toan import chay_gd_co_dinh, chay_lbfgs, chay_nesterov, chay_thuat_toan

BON_PHUONG_AN = ["gd_co_dinh", "nesterov", "cg", "lbfgs"]


# ============================================================
# Logistic L2 và đối chứng Newton
# ============================================================


def test_logistic_cung_seed_cung_du_lieu():
    a = tao_logistic_l2(n=15, seed=3)
    b = tao_logistic_l2(n=15, seed=3)
    c = tao_logistic_l2(n=15, seed=4)
    w = np.linspace(-1.0, 1.0, 15)
    np.testing.assert_array_equal(a.x_star, b.x_star)
    np.testing.assert_array_equal(a.grad(w), b.grad(w))
    assert a.f(w) == b.f(w)
    assert not np.allclose(a.x_star, c.x_star)


def _lech_gradient(f, grad, w: np.ndarray) -> float:
    """Sai lệch tương đối giữa grad và sai phân trung tâm của f."""
    h = 1e-6
    xap_xi = np.array([(f(w + h * e) - f(w - h * e)) / (2.0 * h) for e in np.eye(w.size)])
    return float(np.linalg.norm(grad(w) - xap_xi) / np.linalg.norm(xap_xi))


def test_logistic_gradient_khop_sai_phan_va_bat_duoc_loi_co_y():
    bt = tao_logistic_l2(n=8, seed=1, lam=0.1)
    w = np.random.default_rng(0).standard_normal(8) / 10.0
    assert _lech_gradient(bt.f, bt.grad, w) < 1e-6

    # Cố ý bỏ quên số hạng lam * w: phép kiểm phải phát hiện được
    assert _lech_gradient(bt.f, lambda v: bt.grad(v) - 0.1 * v, w) > 1e-4


@pytest.mark.parametrize("lam", [1.0, 0.1, 0.01])
def test_newton_la_nghiem_va_hang_so_L_mu_dung(lam: float):
    bt = tao_logistic_l2(n=20, seed=2, lam=lam)
    g0 = np.linalg.norm(bt.grad(bt.x0))
    assert np.linalg.norm(bt.grad(bt.x_star)) <= 1e-10 * g0
    assert bt.matvec is None

    # mu ||a-b||^2 <= (grad(a) - grad(b))^T (a-b) và ||grad(a) - grad(b)|| <= L ||a-b||
    rng = np.random.default_rng(5)
    for _ in range(50):
        a, b = rng.standard_normal((2, 20)) * rng.choice([0.01, 0.1, 1.0])
        dg, dx = bt.grad(a) - bt.grad(b), a - b
        assert dg @ dx >= bt.mu * (dx @ dx) * (1.0 - 1e-9)
        assert np.linalg.norm(dg) <= bt.L * np.linalg.norm(dx) * (1.0 + 1e-9)


def test_logistic_khong_tran_so():
    bt = tao_logistic_l2(n=10, seed=0)
    w = np.full(10, 1e4)
    with np.errstate(over="raise", invalid="raise"):
        assert np.isfinite(bt.f(w))
        assert np.all(np.isfinite(bt.grad(w)))


# ============================================================
# Nesterov và L-BFGS
# ============================================================


def test_nesterov_khop_tinh_tay():
    """A=diag(1,4), b=0, x0=(4,4): L=4, mu=1, beta=1/3.

    y0=(4,4)      -> x1 = y0 - g/4 = (3,0) -> y1 = x1 + (x1-x0)/3 = (8/3, -4/3)
    y1            -> x2 = (2,0)            -> y2 = x2 + (x2-x1)/3 = (5/3, 0)
    """
    bt = tao_bac_hai_tuy_chinh(np.diag([1.0, 4.0]), np.zeros(2), x0=np.array([4.0, 4.0]))
    kq1 = chay_nesterov(bt, tol=1e-12, max_iter=1)
    kq2 = chay_nesterov(bt, tol=1e-12, max_iter=2)
    np.testing.assert_allclose(kq1.x, [8.0 / 3.0, -4.0 / 3.0], atol=1e-14)
    np.testing.assert_allclose(kq2.x, [5.0 / 3.0, 0.0], atol=1e-14)
    assert (kq1.so_vong_lap, kq2.so_vong_lap) == (1, 2)


def test_nesterov_tang_theo_can_kappa_con_gd_theo_kappa():
    """kappa tăng 100 lần: Nesterov tăng không quá 10 lần, GD không quá 100 lần.

    Tỉ số đo được thấp hơn hai cận này vì chuẩn dừng tính theo ||g||: thành phần sai số
    ứng với trị riêng nhỏ chỉ góp phần nhỏ vào gradient, nên kappa lớn thì dừng sớm hơn.
    """
    vong = {}
    for kappa in (100.0, 10_000.0):
        bt = tao_bac_hai_trai_deu(n=30, kappa=kappa, seed=0)
        kq_n = chay_nesterov(bt, tol=1e-6, max_iter=20_000)
        kq_g = chay_gd_co_dinh(bt, tol=1e-6, max_iter=300_000)
        assert kq_n.hoi_tu and kq_g.hoi_tu
        vong[kappa] = (kq_n.so_vong_lap, kq_g.so_vong_lap)
    assert 5.0 < vong[10_000.0][0] / vong[100.0][0] <= 10.0
    assert 30.0 < vong[10_000.0][1] / vong[100.0][1] <= 100.0


def test_nesterov_sai_mu_cham_hon():
    bt = tao_bac_hai_trai_deu(n=30, kappa=1000.0, seed=0)

    def so_vong(he_so: float) -> int:
        params = {"nesterov": {"che_do_mu": "nhan_he_so", "he_so_mu": he_so}}
        kq = chay_nesterov(bt, tol=1e-6, max_iter=50_000, params=params)
        assert kq.hoi_tu
        return kq.so_vong_lap

    dung = chay_nesterov(bt, tol=1e-6, max_iter=50_000).so_vong_lap
    assert so_vong(1.0) == dung
    assert so_vong(0.01) > dung
    assert so_vong(10.0) > dung


def test_lbfgs_dung_theo_chuan_2_va_doc_maxcor():
    bt = tao_bac_hai_trai_deu(n=40, kappa=1000.0, seed=1)
    kq = chay_lbfgs(bt, tol=1e-6, max_iter=5000, params={"lbfgs": {"maxcor": 5}}, ghi_lich_su=True)
    assert kq.hoi_tu
    assert "maxcor=5" in kq.ghi_chu_them
    # Dừng đúng ở vòng ĐẦU TIÊN đạt ngưỡng: vòng cuối đạt, mọi vòng trước chưa đạt
    assert len(kq.lich_su_grad) == kq.so_vong_lap + 1
    assert kq.lich_su_grad[-1] <= 1e-6
    assert min(kq.lich_su_grad[:-1]) > 1e-6

    cham_tran = chay_lbfgs(bt, tol=1e-6, max_iter=3)
    assert cham_tran.so_vong_lap == 3 and not cham_tran.hoi_tu


@pytest.mark.parametrize("phuong_an", BON_PHUONG_AN)
def test_bon_thuat_toan_cung_tieu_chuan_dung_va_cung_nghiem(phuong_an: str):
    """Sai số nghiệm phải nằm dưới cận ||x - x*|| <= ||grad f(x)|| / mu."""
    tol = 1e-6
    for bt in (tao_bac_hai_trai_deu(n=25, kappa=100.0, seed=0), tao_logistic_l2(n=25, seed=0, lam=0.1)):
        kq = chay_thuat_toan(phuong_an, bt, tol=tol, max_iter=60_000)
        g0 = np.linalg.norm(bt.grad(bt.x0))
        g_cuoi = np.linalg.norm(bt.grad(kq.x))
        assert kq.hoi_tu
        assert g_cuoi <= 1.05 * tol * g0
        assert np.linalg.norm(kq.x - bt.x_star) <= g_cuoi / bt.mu + 1e-9


@pytest.mark.parametrize("ham", [chay_nesterov, chay_lbfgs])
def test_truong_hop_bien(ham):
    bt = tao_bac_hai_trai_deu(n=10, kappa=10.0, seed=0)
    kq0 = ham(bt, tol=1e-6, max_iter=0)
    assert kq0.so_vong_lap == 0 and not kq0.hoi_tu
    np.testing.assert_array_equal(kq0.x, bt.x0)

    bt_tai_nghiem = tao_bac_hai_tuy_chinh(np.eye(3), np.zeros(3), x0=np.zeros(3))
    kq = ham(bt_tai_nghiem, tol=1e-6, max_iter=10)
    assert kq.so_vong_lap == 0 and kq.hoi_tu


# ============================================================
# Đo chi phí, khoảng tin cậy, thông tin môi trường
# ============================================================


def test_do_thoi_gian_va_bo_nho_bat_duoc_chi_phi_dua_vao():
    """Cố ý cho hàm ngủ 20 ms và cấp phát 8 MB: phép đo phải thấy cả hai."""

    def ham_ton_kem() -> int:
        time.sleep(0.02)
        return np.ones(1_000_000).size

    kq, giay, byte = do_thoi_gian_va_bo_nho(ham_ton_kem)
    assert kq == 1_000_000
    assert giay >= 0.019
    assert 8_000_000 <= byte < 9_000_000


def test_khoang_tin_cay_t_khop_tinh_tay():
    """1..5: tb=3, s=sqrt(2.5), t_{0.975,4}=2.7764 -> biên = 1.9632."""
    kq = khoang_tin_cay_t([1, 2, 3, 4, 5, np.nan, np.inf])
    assert kq["n_mau"] == 5
    assert kq["trung_binh"] == pytest.approx(3.0)
    assert kq["ci_cao"] - 3.0 == pytest.approx(1.9632, abs=1e-4)
    assert 3.0 - kq["ci_thap"] == pytest.approx(1.9632, abs=1e-4)


def test_khoang_tin_cay_t_phu_dung_95_phan_tram():
    """Mô phỏng lặp lại: 4000 bộ 5 mẫu chuẩn, khoảng t phải chứa trung bình thật cỡ 95%."""
    rng = np.random.default_rng(0)
    trung = 0
    for _ in range(4000):
        k = khoang_tin_cay_t(rng.normal(10.0, 2.0, size=5))
        trung += k["ci_thap"] <= 10.0 <= k["ci_cao"]
    assert abs(trung / 4000 - 0.95) < 0.015


def test_khoang_tin_cay_bootstrap():
    x = [1.0, 2.0, 3.0, 4.0, 10.0]
    thap, cao = khoang_tin_cay_bootstrap(x, seed=1)
    assert (thap, cao) == khoang_tin_cay_bootstrap(x, seed=1)
    assert min(x) <= thap < np.mean(x) < cao <= max(x)
    assert khoang_tin_cay_bootstrap([7.0] * 5) == (7.0, 7.0)


def test_luu_thong_tin_moi_truong(tmp_path):
    p = tmp_path / "env_info.json"
    luu_thong_tin_moi_truong(p)
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["numpy"] == np.__version__
    assert {"python", "scipy", "matplotlib", "blas_threads", "lbfgs_fn"} <= d.keys()
