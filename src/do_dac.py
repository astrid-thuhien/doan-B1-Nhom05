from __future__ import annotations

import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

import matplotlib
import numpy as np
import scipy
import yaml
from scipy import stats

from src.bai_toan import BaiToan
from src.thuat_toan import KetQuaGiai


def do_thoi_gian_va_bo_nho(ham_chay: Callable[[], Any]) -> tuple[Any, float, int]:
    """Đo thời gian thực (không bị nhiễu bởi profiler) và bộ nhớ đỉnh qua 2 lượt chạy."""
    t0 = time.perf_counter()
    ket_qua = ham_chay()
    thoi_gian_s = time.perf_counter() - t0

    tracemalloc.start()
    _ = ham_chay()
    _, bo_nho_dinh_byte = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return ket_qua, float(thoi_gian_s), int(bo_nho_dinh_byte)


def tach_nguon_sai_so(bai_toan: BaiToan, ket_qua: KetQuaGiai) -> dict[str, float]:
    """Tách tổng sai số nghiệm thành sai số dừng/tối ưu và sai số làm tròn nền."""
    eps_may = float(np.finfo(np.float64).eps)
    x_ref = bai_toan.x_dung
    x_solve = bai_toan.x_doi_chung_solve

    norm_ref = max(float(np.linalg.norm(x_ref)), 1e-15)
    norm_rhs = max(float(np.linalg.norm(bai_toan.rhs)), 1e-15)

    g_final = bai_toan.gradient(ket_qua.x)
    g_norm = float(np.linalg.norm(g_final))

    sai_so_tong = float(np.linalg.norm(ket_qua.x - x_ref)) / norm_ref
    sai_so_toi_uu = float(np.linalg.norm(ket_qua.x - x_solve)) / norm_ref
    sai_so_lam_tron = float(np.linalg.norm(x_solve - x_ref)) / norm_ref
    phan_du_tuong_doi = g_norm / norm_rhs

    return {
        "sai_so_tong": sai_so_tong,
        "sai_so_toi_uu": sai_so_toi_uu,
        "sai_so_lam_tron": sai_so_lam_tron,
        "phan_du_tuong_doi": phan_du_tuong_doi,
        "can_tren_dieu_kien": bai_toan.kappa * phan_du_tuong_doi,
        "san_lam_tron_ly_thuyet": bai_toan.kappa * eps_may,
    }


def hoi_quy_log_log(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> dict[str, float]:
    """Ước lượng độ dốc p trong mô hình y ~ C * x^p bằng OLS trên thang log10."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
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
    res = stats.linregress(lx, ly)
    return {
        "do_doc": float(res.slope),
        "he_so_chan": float(res.intercept),
        "r2": float(res.rvalue**2),
        "sai_so_chuan_doc": float(res.stderr) if res.stderr is not None else float("nan"),
        "so_diem": int(xa.size),
    }


def khoang_tin_cay_t(gia_tri: list[float] | np.ndarray, muc_tin_cay: float = 0.95) -> dict[str, float | str]:
    """Khoảng tin cậy Student-t cho trung bình mẫu (giả định độc lập, gần chuẩn)."""
    arr = np.asarray(gia_tri, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"trung_binh": float("nan"), "do_lech_chuan": float("nan"), "ci_thap": float("nan"), "ci_cao": float("nan"), "n_mau": 0}

    tb = float(np.mean(arr))
    if n == 1:
        return {"trung_binh": tb, "do_lech_chuan": 0.0, "ci_thap": tb, "ci_cao": tb, "n_mau": 1}

    sd = float(np.std(arr, ddof=1))
    if sd == 0.0:
        return {"trung_binh": tb, "do_lech_chuan": 0.0, "ci_thap": tb, "ci_cao": tb, "n_mau": n}

    t_crit = float(stats.t.ppf(0.5 + muc_tin_cay / 2.0, df=n - 1))
    bien = t_crit * sd / np.sqrt(n)
    return {
        "trung_binh": tb,
        "do_lech_chuan": sd,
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
    """Kiểm chứng khoảng tin cậy phi tham số bằng percentile bootstrap."""
    arr = np.asarray(gia_tri, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1 or np.all(arr == arr[0]):
        val = float(arr[0])
        return val, val

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - muc_tin_cay) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def luu_thong_tin_moi_truong(duong_dan: Path) -> None:
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pyyaml": yaml.__version__,
        "matplotlib": matplotlib.__version__,
    }
    duong_dan.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    