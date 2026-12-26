from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator
from scipy.sparse.linalg import cg as sp_cg

from src.bai_toan import BaiToan


@dataclass
class KetQua:
    """Kết quả trả về chung cho cả 4 thuật toán (GD, CG, Nesterov, L-BFGS)."""

    x: np.ndarray
    so_vong_lap: int
    hoi_tu: bool
    grad_norm_cuoi: float
    f_cuoi: float
    lich_su_grad: list[float] | None = None
    ghi_chu_them: str = ""


class _DatNguongDung(Exception):
    """Tín hiệu nội bộ để ngắt scipy.optimize.minimize đúng lúc đạt ||g||_2 <= tol*||g0||_2."""


def _lay_x0(bai_toan: BaiToan, x0: np.ndarray | None) -> np.ndarray:
    if x0 is None:
        return np.array(bai_toan.x0, dtype=np.float64, copy=True)
    arr = np.array(x0, dtype=np.float64, copy=True)
    if arr.shape != (bai_toan.kich_co,):
        raise ValueError(f"x0 phải có shape ({bai_toan.kich_co},), nhận {arr.shape}")
    return arr


def _kiem_tra_tham_so_dung(tol: float, max_iter: int) -> None:
    if tol <= 0.0 or not np.isfinite(tol):
        raise ValueError("tol phải là số dương hữu hạn")
    if max_iter < 0:
        raise ValueError("max_iter phải >= 0")


# [C09] Hạ gradient bước cố định (tự cài)
def chay_gd_co_dinh(
    bai_toan: BaiToan,
    tol: float,
    max_iter: int,
    params: dict[str, Any] | None = None,
    x0: np.ndarray | None = None,
    ghi_lich_su: bool = False,
) -> KetQua:
    """Giải bài toán bằng GD bước cố định: x_{k+1} = x_k - alpha * grad f(x_k)."""
    _kiem_tra_tham_so_dung(tol, max_iter)
    cfg = params or {}

    if cfg.get("alpha_ghi_de") is not None:
        alpha = float(cfg["alpha_ghi_de"])
        che_do = f"ghi_de={alpha}"
    else:
        che_do = str(cfg.get("gd_che_do_buoc", "1_tren_L"))
        if che_do == "1_tren_L":
            alpha = 1.0 / bai_toan.L
        elif che_do == "toi_uu":
            alpha = 2.0 / (bai_toan.L + bai_toan.mu)
        else:
            raise ValueError(f"gd_che_do_buoc không hợp lệ: {che_do}")

    x = _lay_x0(bai_toan, x0)
    g = bai_toan.grad(x)
    g0_norm = float(np.linalg.norm(g))
    if g0_norm == 0.0:
        return KetQua(
            x=x,
            so_vong_lap=0,
            hoi_tu=True,
            grad_norm_cuoi=0.0,
            f_cuoi=float(bai_toan.f(x)),
            lich_su_grad=[0.0] if ghi_lich_su else None,
            ghi_chu_them=f"bien_the=gd_co_dinh;buoc={che_do}",
        )

    nguong = tol * g0_norm
    lich_su = [1.0] if ghi_lich_su else None
    g_norm = g0_norm

    for k in range(1, max_iter + 1):
        x = x - alpha * g
        g = bai_toan.grad(x)
        g_norm = float(np.linalg.norm(g))

        if not np.isfinite(g_norm):
            if ghi_lich_su and lich_su is not None:
                lich_su.append(float("inf"))
            return KetQua(
                x=x,
                so_vong_lap=k,
                hoi_tu=False,
                grad_norm_cuoi=float("inf"),
                f_cuoi=float("inf"),
                lich_su_grad=lich_su,
                ghi_chu_them=f"bien_the=gd_co_dinh;buoc={che_do};phan_ky=True",
            )

        if ghi_lich_su and lich_su is not None:
            lich_su.append(g_norm / g0_norm)

        if g_norm <= nguong:
            return KetQua(
                x=x,
                so_vong_lap=k,
                hoi_tu=True,
                grad_norm_cuoi=g_norm / g0_norm,
                f_cuoi=float(bai_toan.f(x)),
                lich_su_grad=lich_su,
                ghi_chu_them=f"bien_the=gd_co_dinh;buoc={che_do}",
            )

    return KetQua(
        x=x,
        so_vong_lap=max_iter,
        hoi_tu=False,
        grad_norm_cuoi=g_norm / g0_norm,
        f_cuoi=float(bai_toan.f(x)),
        lich_su_grad=lich_su,
        ghi_chu_them=f"bien_the=gd_co_dinh;buoc={che_do}",
    )


# [C10] Gradient liên hợp tuyến tính (scipy.sparse.linalg.cg) cho Bậc hai & Ridge
def chay_linear_cg(
    bai_toan: BaiToan,
    tol: float,
    max_iter: int,
    x0: np.ndarray | None = None,
    ghi_lich_su: bool = False,
) -> KetQua:
    """Giải hệ SPD bằng Linear CG qua dịch biến x = x0 + d để khớp điều kiện dừng chung."""
    _kiem_tra_tham_so_dung(tol, max_iter)
    if bai_toan.matvec is None:
        raise ValueError(
            f"Bài toán '{bai_toan.ten}' không có matvec; hãy dùng chay_nonlinear_cg."
        )

    x_init = _lay_x0(bai_toan, x0)
    g0 = bai_toan.grad(x_init)
    g0_norm = float(np.linalg.norm(g0))
    if g0_norm == 0.0:
        return KetQua(
            x=x_init,
            so_vong_lap=0,
            hoi_tu=True,
            grad_norm_cuoi=0.0,
            f_cuoi=float(bai_toan.f(x_init)),
            lich_su_grad=[0.0] if ghi_lich_su else None,
            ghi_chu_them="bien_the=linear_cg",
        )
    if max_iter == 0:
        return KetQua(
            x=x_init,
            so_vong_lap=0,
            hoi_tu=False,
            grad_norm_cuoi=1.0,
            f_cuoi=float(bai_toan.f(x_init)),
            lich_su_grad=[1.0] if ghi_lich_su else None,
            ghi_chu_them="bien_the=linear_cg",
        )

    # Giải H d = -g0 từ d0 = 0 để phần dư tương đối khớp ||grad(x_k)||_2 / ||grad(x_0)||_2
    n = bai_toan.kich_co
    op = LinearOperator(shape=(n, n), matvec=bai_toan.matvec, dtype=np.float64)
    so_buoc = 0
    lich_su = [1.0] if ghi_lich_su else None

    def callback(d_k: np.ndarray) -> None:
        nonlocal so_buoc
        so_buoc += 1
        if ghi_lich_su and lich_su is not None:
            g_k = bai_toan.grad(x_init + d_k)
            lich_su.append(float(np.linalg.norm(g_k)) / g0_norm)

    cg_params = inspect.signature(sp_cg).parameters
    kwargs: dict[str, Any] = {
        "x0": np.zeros(n, dtype=np.float64),
        "maxiter": max_iter,
        "atol": 0.0,
        "callback": callback,
    }
    if "rtol" in cg_params:
        kwargs["rtol"] = tol
    else:
        kwargs["tol"] = tol

    d_sol, info = sp_cg(op, -g0, **kwargs)
    x_sol = x_init + d_sol
    g_cuoi = bai_toan.grad(x_sol)
    chuan_tuong_doi = float(np.linalg.norm(g_cuoi)) / g0_norm
    hoi_tu = (
        (info == 0)
        and np.isfinite(chuan_tuong_doi)
        and (chuan_tuong_doi <= tol * 1.05)
    )

    return KetQua(
        x=x_sol,
        so_vong_lap=so_buoc,
        hoi_tu=hoi_tu,
        grad_norm_cuoi=chuan_tuong_doi,
        f_cuoi=float(bai_toan.f(x_sol)),
        lich_su_grad=lich_su,
        ghi_chu_them=f"bien_the=linear_cg;info={info}",
    )


# [C11] Gradient liên hợp phi tuyến (scipy.optimize.minimize method='CG') cho Logistic L2
def chay_nonlinear_cg(
    bai_toan: BaiToan,
    tol: float,
    max_iter: int,
    x0: np.ndarray | None = None,
    ghi_lich_su: bool = False,
) -> KetQua:
    """Giải bài toán phi tuyến (Logistic L2) bằng Polak-Ribiere CG của SciPy."""
    _kiem_tra_tham_so_dung(tol, max_iter)
    x_init = _lay_x0(bai_toan, x0)
    g0 = bai_toan.grad(x_init)
    g0_norm = float(np.linalg.norm(g0))
    if g0_norm == 0.0:
        return KetQua(
            x=x_init,
            so_vong_lap=0,
            hoi_tu=True,
            grad_norm_cuoi=0.0,
            f_cuoi=float(bai_toan.f(x_init)),
            lich_su_grad=[0.0] if ghi_lich_su else None,
            ghi_chu_them="bien_the=nonlinear_cg",
        )
    if max_iter == 0:
        return KetQua(
            x=x_init,
            so_vong_lap=0,
            hoi_tu=False,
            grad_norm_cuoi=1.0,
            f_cuoi=float(bai_toan.f(x_init)),
            lich_su_grad=[1.0] if ghi_lich_su else None,
            ghi_chu_them="bien_the=nonlinear_cg",
        )

    nguong = tol * g0_norm
    # Vì ||g||_2 <= sqrt(n) * ||g||_inf nên siết gtol để SciPy không dừng sớm hơn chuẩn 2
    gtol_inf = nguong / np.sqrt(bai_toan.kich_co)

    so_buoc = 0
    x_best = x_init.copy()
    lich_su = [1.0] if ghi_lich_su else None
    dung_boi_callback = False

    def callback(xk: np.ndarray) -> None:
        nonlocal so_buoc, x_best, dung_boi_callback
        so_buoc += 1
        x_best = np.array(xk, dtype=np.float64, copy=True)
        g_norm = float(np.linalg.norm(bai_toan.grad(x_best)))
        if ghi_lich_su and lich_su is not None:
            lich_su.append(g_norm / g0_norm)
        if not np.isfinite(g_norm):
            raise _DatNguongDung()
        if g_norm <= nguong:
            dung_boi_callback = True
            raise _DatNguongDung()

    try:
        res = minimize(
            bai_toan.f,
            x_init,
            jac=bai_toan.grad,
            method="CG",
            callback=callback,
            options={"gtol": gtol_inf, "maxiter": max_iter},
        )
        x_sol = np.array(res.x, dtype=np.float64, copy=True)
        so_buoc = max(so_buoc, int(res.nit))
        trang_thai = f"status={res.status}"
    except _DatNguongDung:
        x_sol = x_best
        trang_thai = "callback_stop" if dung_boi_callback else "phan_ky"

    g_cuoi = bai_toan.grad(x_sol)
    chuan_tuong_doi = float(np.linalg.norm(g_cuoi)) / g0_norm
    hoi_tu = np.isfinite(chuan_tuong_doi) and (chuan_tuong_doi <= tol * 1.05)

    return KetQua(
        x=x_sol,
        so_vong_lap=so_buoc,
        hoi_tu=hoi_tu,
        grad_norm_cuoi=chuan_tuong_doi,
        f_cuoi=float(bai_toan.f(x_sol)),
        lich_su_grad=lich_su,
        ghi_chu_them=f"bien_the=nonlinear_cg;{trang_thai}",
    )


# --- PHẦN CỦA NGUYỄN THỊ THU HIỀN (24110016) ---
# Thu Hiền bổ sung chay_nesterov(...) và chay_lbfgs(...) trả về cùng KetQua,
# rồi gắn hai nhánh "nesterov" và "lbfgs" vào chay_thuat_toan() dưới đây.


def chay_thuat_toan(
    phuong_an: str,
    bai_toan: BaiToan,
    tol: float,
    max_iter: int,
    params: dict[str, Any] | None = None,
    x0: np.ndarray | None = None,
    ghi_lich_su: bool = False,
) -> KetQua:
    """Bộ điều phối chung cho 4 thuật toán của Nhóm 05."""
    if phuong_an == "gd_co_dinh":
        return chay_gd_co_dinh(
            bai_toan,
            tol=tol,
            max_iter=max_iter,
            params=params,
            x0=x0,
            ghi_lich_su=ghi_lich_su,
        )
    if phuong_an == "cg":
        if bai_toan.matvec is not None and bai_toan.ten != "logistic_l2":
            return chay_linear_cg(
                bai_toan,
                tol=tol,
                max_iter=max_iter,
                x0=x0,
                ghi_lich_su=ghi_lich_su,
            )
        return chay_nonlinear_cg(
            bai_toan,
            tol=tol,
            max_iter=max_iter,
            x0=x0,
            ghi_lich_su=ghi_lich_su,
        )
    raise ValueError(f"Phương án chưa được đăng ký: {phuong_an}")


if __name__ == "__main__":
    from src.bai_toan import tao_bac_hai_trai_deu, tao_bac_hai_tuy_chinh

    bt_s6 = tao_bac_hai_tuy_chinh(
        np.diag([1.0, 5.0]), np.zeros(2), x0=np.array([5.0, 1.0])
    )
    kq_s6 = chay_gd_co_dinh(
        bt_s6, tol=1e-12, max_iter=1, params={"alpha_ghi_de": 0.2}
    )
    print(f"Slide 6 GD (1 bước): x={kq_s6.x}")

    bt_s7 = tao_bac_hai_tuy_chinh(
        np.array([[4.0, 1.0], [1.0, 3.0]]),
        np.array([1.0, 2.0]),
        x0=np.zeros(2),
    )
    kq_s7 = chay_linear_cg(bt_s7, tol=1e-12, max_iter=10)
    print(
        f"Slide 7 CG (2 bước): iter={kq_s7.so_vong_lap}, "
        f"x={np.round(kq_s7.x, 8)}, hoi_tu={kq_s7.hoi_tu}"
    )

    bt_100 = tao_bac_hai_trai_deu(n=80, kappa=100.0, seed=0)
    kq_gd = chay_gd_co_dinh(bt_100, tol=1e-6, max_iter=5000)
    kq_cg = chay_linear_cg(bt_100, tol=1e-6, max_iter=5000)
    print(
        f"n=80, kappa=100 | GD(1/L): iter={kq_gd.so_vong_lap:4d}, "
        f"hoi_tu={kq_gd.hoi_tu}, grad={kq_gd.grad_norm_cuoi:.2e}"
    )
    print(
        f"n=80, kappa=100 | CG     : iter={kq_cg.so_vong_lap:4d}, "
        f"hoi_tu={kq_cg.hoi_tu}, grad={kq_cg.grad_norm_cuoi:.2e}"
    )
