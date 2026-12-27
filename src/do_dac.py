from __future__ import annotations

import json
import os
import platform
import sys
import time
import tracemalloc
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import stats

from src.bai_toan import BaiToan
from src.thuat_toan import KetQua


# [C12] Tách tổng sai số nghiệm thành các thành phần riêng biệt
def tach_nguon_sai_so(bai_toan: BaiToan, ket_qua: KetQua) -> dict[str, float]:
    """Tách tổng sai số nghiệm thành sai số tối ưu/dừng sớm và sai số làm tròn/lập bài toán."""
    eps_may = float(np.finfo(np.float64).eps)
    x_ref = np.asarray(bai_toan.x_star, dtype=np.float64)
    x_hat = np.asarray(ket_qua.x, dtype=np.float64)

    ref_hop_le = bool(np.all(np.isfinite(x_ref)))
    hat_hop_le = bool(np.all(np.isfinite(x_hat)))

    norm_ref = float(np.linalg.norm(x_ref)) if ref_hop_le else 0.0
    mau_ref = norm_ref if norm_ref > 0.0 else 1.0

    # Tránh gọi grad(x_hat) khi x_hat có inf/nan để không phát sinh RuntimeWarning
    if not hat_hop_le:
        co_nan = bool(np.any(np.isnan(x_hat)))
        phan_du_tuong_doi = float("nan") if co_nan else float("inf")
        sai_so_tong = float("nan") if (co_nan or not ref_hop_le) else float("inf")
    else:
        g_final = np.asarray(bai_toan.grad(x_hat), dtype=np.float64)
        g_norm = float(np.linalg.norm(g_final))
        norm_rhs = float(np.linalg.norm(bai_toan.b)) if bai_toan.b is not None else 0.0
        if norm_rhs > 0.0:
            phan_du_tuong_doi = g_norm / norm_rhs
        else:
            g0_norm = float(np.linalg.norm(bai_toan.grad(bai_toan.x0)))
            phan_du_tuong_doi = (g_norm / g0_norm) if g0_norm > 0.0 else g_norm

        sai_so_tong = (
            float(np.linalg.norm(x_hat - x_ref)) / mau_ref
            if ref_hop_le
            else float("nan")
        )

    # Dùng x_solve (solve(A, b) với bậc hai; phương trình chuẩn X^T X với Ridge)
    x_solve = bai_toan.x_solve
    if x_solve is not None:
        x_sol_arr = np.asarray(x_solve, dtype=np.float64)
        co_solve_hop_le = bool(np.all(np.isfinite(x_sol_arr))) and ref_hop_le
    else:
        x_sol_arr = None
        co_solve_hop_le = False

    if co_solve_hop_le and x_sol_arr is not None:
        sai_so_lam_tron = float(np.linalg.norm(x_sol_arr - x_ref)) / mau_ref
        if hat_hop_le:
            sai_so_toi_uu = float(np.linalg.norm(x_hat - x_sol_arr)) / mau_ref
        else:
            sai_so_toi_uu = float("nan") if np.any(np.isnan(x_hat)) else float("inf")
    else:
        sai_so_lam_tron = float("nan")
        sai_so_toi_uu = float("nan")

    kappa = float(bai_toan.kappa)
    can_tren_dieu_kien = (
        kappa * phan_du_tuong_doi
        if (np.isfinite(kappa) and np.isfinite(phan_du_tuong_doi))
        else float("nan")
    )
    san_lam_tron_ly_thuyet = kappa * eps_may if np.isfinite(kappa) else float("nan")

    return {
        "sai_so_tong": sai_so_tong,
        "sai_so_toi_uu": sai_so_toi_uu,
        "sai_so_lam_tron": sai_so_lam_tron,
        "phan_du_tuong_doi": phan_du_tuong_doi,
        "can_tren_dieu_kien": can_tren_dieu_kien,
        "san_lam_tron_ly_thuyet": san_lam_tron_ly_thuyet,
    }


# [C14] Hồi quy độ dốc trên thang log10
def hoi_quy_log_log(
    x: list[float] | np.ndarray,
    y: list[float] | np.ndarray,
) -> dict[str, float | int]:
    """Ước lượng độ dốc p trong mô hình y ~ C * x^p bằng OLS trên thang log10."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 1 or ya.ndim != 1 or xa.size != ya.size:
        raise ValueError("x và y phải là hai mảng 1 chiều cùng kích cỡ")

    mask = np.isfinite(xa) & np.isfinite(ya) & (xa > 0.0) & (ya > 0.0)
    xa, ya = xa[mask], ya[mask]

    if xa.size < 2 or np.unique(xa).size < 2:
        return {
            "do_doc": float("nan"),
            "he_so_chan": float("nan"),
            "r2": float("nan"),
            "sai_so_chuan_doc": float("nan"),
            "so_diem": int(xa.size),
        }

    lx = np.log10(xa)
    ly = np.log10(ya)
    # Xử lý riêng trường hợp y hoàn toàn phẳng (độ dốc = 0, ví dụ CG phổ gom cụm)
    if np.all(ly == ly[0]):
        return {
            "do_doc": 0.0,
            "he_so_chan": float(ly[0]),
            "r2": 1.0,
            "sai_so_chuan_doc": 0.0,
            "so_diem": int(xa.size),
        }

    res = stats.linregress(lx, ly)
    return {
        "do_doc": float(res.slope),
        "he_so_chan": float(res.intercept),
        "r2": float(res.rvalue**2),
        "sai_so_chuan_doc": float(res.stderr) if res.stderr is not None else float("nan"),
        "so_diem": int(xa.size),
    }


# [Hỗ trợ C15] Lọc điểm hội tụ trước khi hồi quy vòng lặp theo kappa
def hoi_quy_log_log_co_loc(
    x: list[float] | np.ndarray,
    y: list[float] | np.ndarray,
    hoi_tu: list[bool | int] | np.ndarray,
) -> dict[str, float | int]:
    """Lọc các điểm hội tụ trước khi hồi quy log-log, trả kèm tỷ lệ hội tụ và số điểm bị lọc."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    ht = np.asarray(hoi_tu, dtype=bool)
    if xa.ndim != 1 or ya.ndim != 1 or ht.ndim != 1 or not (xa.size == ya.size == ht.size):
        raise ValueError("x, y và hoi_tu phải là ba mảng 1 chiều cùng kích cỡ")

    tong = int(ht.size)
    ty_le = float(np.mean(ht)) if tong > 0 else float("nan")
    so_bi_loc = int(tong - int(np.sum(ht)))
    reg = hoi_quy_log_log(xa[ht], ya[ht])
    return {
        **reg,
        "ty_le_hoi_tu": ty_le,
        "so_diem_bi_loc": so_bi_loc,
    }


# --- PHẦN CỦA NGUYỄN THỊ THU HIỀN (24110016) ---


def do_thoi_gian_va_bo_nho(
    ham_chay: Callable[[], Any],
    so_lan_do: int = 3,
    nguong_chay_lau_s: float = 0.2,
) -> tuple[Any, float, int]:
    """Trả về (kết quả, thời gian giây, bộ nhớ đỉnh byte) của một lần gọi ham_chay().

    - Thời gian: trung vị của so_lan_do lượt bấm giờ, để một lượt bị hệ điều hành chen
      ngang không làm hỏng số đo. Lượt nào đã dài hơn nguong_chay_lau_s thì không lặp nữa.
    - Bộ nhớ: đo ở một lượt riêng, vì tracemalloc làm chương trình chậm đi rõ rệt.
      Đây là bộ nhớ thuật toán cấp phát thêm, không gồm dữ liệu bài toán có sẵn.
    """
    if so_lan_do < 1:
        raise ValueError("so_lan_do phải >= 1")

    cac_lan: list[float] = []
    ket_qua: Any = None
    for _ in range(so_lan_do):
        bat_dau = time.perf_counter()
        ket_qua = ham_chay()
        cac_lan.append(time.perf_counter() - bat_dau)
        if cac_lan[-1] > nguong_chay_lau_s:
            break

    tracemalloc.start()
    try:
        ham_chay()
        _, dinh_byte = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return ket_qua, float(np.median(cac_lan)), int(dinh_byte)


def khoang_tin_cay_t(
    gia_tri: list[float] | np.ndarray,
    muc_tin_cay: float = 0.95,
) -> dict[str, float | int]:
    """Khoảng tin cậy Student-t cho trung bình: tb ± t_{n-1} * s / sqrt(n).

    Giả định: các hạt giống độc lập và giá trị đo có phân phối gần chuẩn.
    Giá trị nan/inf (lượt phân kỳ) bị loại; n_mau là số giá trị còn lại.
    """
    if not (0.0 < muc_tin_cay < 1.0):
        raise ValueError("muc_tin_cay phải nằm trong (0, 1)")
    arr = np.asarray(gia_tri, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    nan = float("nan")
    if n == 0:
        return {"trung_binh": nan, "do_lech_chuan": nan, "ci_thap": nan, "ci_cao": nan, "n_mau": 0}

    tb = float(np.mean(arr))
    if n == 1:
        # Một mẫu thì không ước lượng được độ phân tán, nên không có khoảng tin cậy
        return {"trung_binh": tb, "do_lech_chuan": nan, "ci_thap": nan, "ci_cao": nan, "n_mau": 1}

    s = float(np.std(arr, ddof=1))
    t_toi_han = float(stats.t.ppf(0.5 + muc_tin_cay / 2.0, df=n - 1))
    bien = t_toi_han * s / float(np.sqrt(n))
    return {
        "trung_binh": tb,
        "do_lech_chuan": s,
        "ci_thap": tb - bien,
        "ci_cao": tb + bien,
        "n_mau": n,
    }


def khoang_tin_cay_bootstrap(
    gia_tri: list[float] | np.ndarray,
    seed: int = 0,
    n_boot: int = 2000,
    muc_tin_cay: float = 0.95,
) -> tuple[float, float]:
    """Khoảng tin cậy bootstrap phân vị cho trung bình, không cần giả định phân phối chuẩn.

    Lấy mẫu lại có hoàn lại n_boot lần, tính trung bình mỗi lần, rồi lấy hai phân vị.
    Lưu ý: với cỡ mẫu nhỏ (5 hạt giống), khoảng này thường hẹp hơn mức cần có.
    """
    if not (0.0 < muc_tin_cay < 1.0):
        raise ValueError("muc_tin_cay phải nằm trong (0, 1)")
    if n_boot < 1:
        raise ValueError("n_boot phải >= 1")
    arr = np.asarray(gia_tri, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    chi_so = rng.integers(0, arr.size, size=(n_boot, arr.size))
    trung_binh_boot = arr[chi_so].mean(axis=1)
    duoi = (1.0 - muc_tin_cay) / 2.0
    thap, cao = np.quantile(trung_binh_boot, [duoi, 1.0 - duoi])
    return float(thap), float(cao)


def luu_thong_tin_moi_truong(duong_dan: str | Path) -> None:
    """Ghi phiên bản Python, thư viện, hệ điều hành và số luồng BLAS ra tệp JSON."""
    bien_luong = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    thong_tin = {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "so_nhan_cpu": os.cpu_count(),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "pyyaml": version("pyyaml"),
        "matplotlib": version("matplotlib"),
        "blas_threads": {ten: os.environ.get(ten) for ten in bien_luong},
        "cg_linear_fn": "scipy.sparse.linalg.cg",
        "cg_nonlinear_fn": "scipy.optimize.minimize(method='CG')",
        "lbfgs_fn": "scipy.optimize.minimize(method='L-BFGS-B')",
    }
    p = Path(duong_dan)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(thong_tin, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    from src.bai_toan import tao_bac_hai_trai_deu, tao_ridge_lech_thang
    from src.thuat_toan import chay_linear_cg

    bt_q = tao_bac_hai_trai_deu(80, 1e6, seed=0)
    kq_q = chay_linear_cg(bt_q, tol=1e-6, max_iter=2000)
    ss_q = tach_nguon_sai_so(bt_q, kq_q)
    print("Bậc hai (n=80, kappa=1e6, CG):", {k: f"{v:.2e}" for k, v in ss_q.items()})

    bt_r = tao_ridge_lech_thang(80, seed=0, do_lech_thang=15.0)
    kq_r = chay_linear_cg(bt_r, tol=1e-6, max_iter=2000)
    ss_r = tach_nguon_sai_so(bt_r, kq_r)
    print("Ridge (n=80, scale=15, CG)   :", {k: f"{v:.2e}" for k, v in ss_r.items()})

    reg = hoi_quy_log_log([10, 100, 1000], [3 * 10**0.5, 3 * 100**0.5, 3 * 1000**0.5])
    print(
        "Hồi quy y=3*x^0.5            :",
        {k: (round(v, 6) if isinstance(v, float) else v) for k, v in reg.items()},
    )
