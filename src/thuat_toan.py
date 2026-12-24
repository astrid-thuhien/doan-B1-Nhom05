from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator
from scipy.sparse.linalg import cg as sp_cg

from src.bai_toan import BaiToan


@dataclass
class KetQuaGiai:
    x: np.ndarray
    so_vong_lap: int
    hoi_tu: bool
    chuan_grad_cuoi: float
    lich_su_grad: list[float] | None = None


def _chuan_bi_x0(bai_toan: BaiToan, x0: np.ndarray | None) -> np.ndarray:
    if x0 is None:
        return np.zeros(bai_toan.kich_co, dtype=np.float64)
    return np.array(x0, dtype=np.float64, copy=True)


def giai_gd(
    bai_toan: BaiToan,
    tol: float,
    max_iter: int,
    x0: np.ndarray | None = None,
    che_do_buoc: str = "toi_uu",
    alpha_ghi_de: float | None = None,
    ghi_lich_su: bool = False,
) -> KetQuaGiai:
    x = _chuan_bi_x0(bai_toan, x0)
    if alpha_ghi_de is not None:
        alpha = float(alpha_ghi_de)
    elif che_do_buoc == "toi_uu":
        alpha = 2.0 / (bai_toan.L + bai_toan.mu)
    elif che_do_buoc == "1_tren_L":
        alpha = 1.0 / bai_toan.L
    else:
        raise ValueError(f"che_do_buoc không hợp lệ: {che_do_buoc}")

    g = bai_toan.gradient(x)
    g0_norm = float(np.linalg.norm(g))
    if g0_norm == 0.0:
        return KetQuaGiai(x=x, so_vong_lap=0, hoi_tu=True, chuan_grad_cuoi=0.0, lich_su_grad=[0.0] if ghi_lich_su else None)

    nguong = tol * g0_norm
    lich_su = [1.0] if ghi_lich_su else None
    g_norm = g0_norm

    for k in range(1, max_iter + 1):
        x = x - alpha * g
        g = bai_toan.gradient(x)
        g_norm = float(np.linalg.norm(g))
        if ghi_lich_su and lich_su is not None:
            lich_su.append(g_norm / g0_norm)
        if not np.isfinite(g_norm):
            return KetQuaGiai(x=x, so_vong_lap=k, hoi_tu=False, chuan_grad_cuoi=float("inf"), lich_su_grad=lich_su)
        if g_norm <= nguong:
            return KetQuaGiai(x=x, so_vong_lap=k, hoi_tu=True, chuan_grad_cuoi=g_norm / g0_norm, lich_su_grad=lich_su)

    return KetQuaGiai(x=x, so_vong_lap=max_iter, hoi_tu=False, chuan_grad_cuoi=g_norm / g0_norm, lich_su_grad=lich_su)


def giai_nesterov(
    bai_toan: BaiToan,
    tol: float,
    max_iter: int,
    x0: np.ndarray | None = None,
    chu_ky_dong_bo: int = 200,
    ghi_lich_su: bool = False,
) -> KetQuaGiai:
    x = _chuan_bi_x0(bai_toan, x0)
    y = x.copy()
    alpha = 1.0 / bai_toan.L
    sqrt_k = np.sqrt(bai_toan.kappa)
    beta = (sqrt_k - 1.0) / (sqrt_k + 1.0)

    g_x = bai_toan.gradient(x)
    g0_norm = float(np.linalg.norm(g_x))
    if g0_norm == 0.0:
        return KetQuaGiai(x=x, so_vong_lap=0, hoi_tu=True, chuan_grad_cuoi=0.0, lich_su_grad=[0.0] if ghi_lich_su else None)

    g_y = g_x.copy()
    nguong = tol * g0_norm
    lich_su = [1.0] if ghi_lich_su else None
    g_norm = g0_norm

    for k in range(1, max_iter + 1):
        x_new = y - alpha * g_y
        g_x_new = bai_toan.gradient(x_new)
        g_norm = float(np.linalg.norm(g_x_new))
        if ghi_lich_su and lich_su is not None:
            lich_su.append(g_norm / g0_norm)

        if not np.isfinite(g_norm):
            return KetQuaGiai(x=x_new, so_vong_lap=k, hoi_tu=False, chuan_grad_cuoi=float("inf"), lich_su_grad=lich_su)
        if g_norm <= nguong:
            return KetQuaGiai(x=x_new, so_vong_lap=k, hoi_tu=True, chuan_grad_cuoi=g_norm / g0_norm, lich_su_grad=lich_su)

        y = x_new + beta * (x_new - x)
        # Tận dụng tính tuyến tính của gradient để chỉ tốn 1 lần matvec/vòng lặp,
        # đồng bộ lại định kỳ để triệt tiêu sai số làm tròn tích lũy.
        if k % chu_ky_dong_bo == 0:
            g_y = bai_toan.gradient(y)
        else:
            g_y = g_x_new + beta * (g_x_new - g_x)
        x = x_new
        g_x = g_x_new

    return KetQuaGiai(x=x, so_vong_lap=max_iter, hoi_tu=False, chuan_grad_cuoi=g_norm / g0_norm, lich_su_grad=lich_su)


def giai_cg(
    bai_toan: BaiToan,
    tol: float,
    max_iter: int,
    x0: np.ndarray | None = None,
    ghi_lich_su: bool = False,
) -> KetQuaGiai:
    x_init = _chuan_bi_x0(bai_toan, x0)
    g0 = bai_toan.gradient(x_init)
    g0_norm = float(np.linalg.norm(g0))
    if g0_norm == 0.0:
        return KetQuaGiai(x=x_init, so_vong_lap=0, hoi_tu=True, chuan_grad_cuoi=0.0, lich_su_grad=[0.0] if ghi_lich_su else None)

    if max_iter <= 0:
        return KetQuaGiai(x=x_init, so_vong_lap=0, hoi_tu=False, chuan_grad_cuoi=1.0, lich_su_grad=[1.0] if ghi_lich_su else None)

    # Giải hệ dịch biến H d = -g0 với d0 = 0 để tương thích hoàn toàn khi b = 0
    # và khớp đúng tiêu chuẩn dừng ||grad(x_k)|| / ||grad(x_0)|| <= tol.
    n = bai_toan.kich_co
    op = LinearOperator(shape=(n, n), matvec=bai_toan.matvec, dtype=np.float64)
    so_buoc = 0
    lich_su = [1.0] if ghi_lich_su else None

    def callback(d_k: np.ndarray) -> None:
        nonlocal so_buoc
        so_buoc += 1
        if ghi_lich_su and lich_su is not None:
            g_k = bai_toan.gradient(x_init + d_k)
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
    g_cuoi = bai_toan.gradient(x_sol)
    chuan_tuong_doi = float(np.linalg.norm(g_cuoi)) / g0_norm
    hoi_tu = (info == 0) and (chuan_tuong_doi <= tol * 1.05) and np.isfinite(chuan_tuong_doi)

    return KetQuaGiai(
        x=x_sol,
        so_vong_lap=so_buoc,
        hoi_tu=hoi_tu,
        chuan_grad_cuoi=chuan_tuong_doi,
        lich_su_grad=lich_su,
    )


def giai_adam(
    bai_toan: BaiToan,
    tol: float,
    max_iter: int,
    x0: np.ndarray | None = None,
    lr: float = 0.05,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1.0e-8,
    ghi_lich_su: bool = False,
) -> KetQuaGiai:
    x = _chuan_bi_x0(bai_toan, x0)
    g = bai_toan.gradient(x)
    g0_norm = float(np.linalg.norm(g))
    if g0_norm == 0.0:
        return KetQuaGiai(x=x, so_vong_lap=0, hoi_tu=True, chuan_grad_cuoi=0.0, lich_su_grad=[0.0] if ghi_lich_su else None)

    m = np.zeros_like(x)
    v = np.zeros_like(x)
    nguong = tol * g0_norm
    lich_su = [1.0] if ghi_lich_su else None
    g_norm = g0_norm

    for k in range(1, max_iter + 1):
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1**k)
        v_hat = v / (1.0 - beta2**k)
        x = x - lr * m_hat / (np.sqrt(v_hat) + eps)

        g = bai_toan.gradient(x)
        g_norm = float(np.linalg.norm(g))
        if ghi_lich_su and lich_su is not None:
            lich_su.append(g_norm / g0_norm)
        if not np.isfinite(g_norm):
            return KetQuaGiai(x=x, so_vong_lap=k, hoi_tu=False, chuan_grad_cuoi=float("inf"), lich_su_grad=lich_su)
        if g_norm <= nguong:
            return KetQuaGiai(x=x, so_vong_lap=k, hoi_tu=True, chuan_grad_cuoi=g_norm / g0_norm, lich_su_grad=lich_su)

    return KetQuaGiai(x=x, so_vong_lap=max_iter, hoi_tu=False, chuan_grad_cuoi=g_norm / g0_norm, lich_su_grad=lich_su)


def chay_thuat_toan(
    phuong_an: str,
    bai_toan: BaiToan,
    cfg_tt: dict[str, Any],
    tol: float,
    max_iter: int,
    x0: np.ndarray | None = None,
    ghi_lich_su: bool = False,
) -> KetQuaGiai:
    if phuong_an == "gd_co_dinh":
        return giai_gd(
            bai_toan,
            tol=tol,
            max_iter=max_iter,
            x0=x0,
            che_do_buoc=cfg_tt.get("gd_che_do_buoc", "toi_uu"),
            ghi_lich_su=ghi_lich_su,
        )
    if phuong_an == "nesterov":
        return giai_nesterov(bai_toan, tol=tol, max_iter=max_iter, x0=x0, ghi_lich_su=ghi_lich_su)
    if phuong_an == "cg":
        return giai_cg(bai_toan, tol=tol, max_iter=max_iter, x0=x0, ghi_lich_su=ghi_lich_su)
    if phuong_an == "adam":
        cfg_adam = cfg_tt.get("adam", {})
        return giai_adam(
            bai_toan,
            tol=tol,
            max_iter=max_iter,
            x0=x0,
            lr=float(cfg_adam.get("lr", 0.05)),
            beta1=float(cfg_adam.get("beta1", 0.9)),
            beta2=float(cfg_adam.get("beta2", 0.999)),
            eps=float(cfg_adam.get("eps", 1.0e-8)),
            ghi_lich_su=ghi_lich_su,
        )
    raise ValueError(f"Phương án không được hỗ trợ: {phuong_an}")
    