"""Điểm vào duy nhất chạy toàn bộ thực nghiệm Nhóm 05 — Đề tài B1.
 
Chủ đề: Số điều kiện quyết định điều gì.
Nhóm 05:
- Nguyễn Thảo Anh (24110001): gd_co_dinh, cg; Bậc hai & Ridge (SVD); tách sai số,
  hồi quy vòng lặp theo kappa, TN nghịch CG.
- Nguyễn Thị Thu Hiền (24110016): nesterov, lbfgs; Logistic L2 (đối chứng Newton);
  đo chi phí thời gian/bộ nhớ, khoảng tin cậy, kiểm thử pytest.
 
Chạy tại thư mục gốc đồ án:
    python scripts/run_all.py --config config.yaml
(Khi phần Thu Hiền chưa ghép, script tự phát hiện và tạm chạy phần đã có của Thảo Anh;
ngay khi Thu Hiền bổ sung tao_logistic_l2, nesterov, lbfgs và 4 hàm đo/KTC, script tự
kích hoạt đầy đủ 4 thuật toán × 4 họ bài toán.)
"""
 
from __future__ import annotations
 
import os
 
# Cố định 1 luồng BLAS trước khi nạp numpy/scipy để đo thời gian ổn định và tái lập tốt
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
 
import argparse
import csv
import json
import platform
import sys
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable
 
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
 
import matplotlib
 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import yaml
from scipy import stats
 
from src.bai_toan import (
    BaiToan,
    tao_bac_hai_gom_cum,
    tao_bac_hai_trai_deu,
    tao_bac_hai_tuy_chinh,
    tao_ridge_lech_thang,
)
from src.do_dac import (
    hoi_quy_log_log_co_loc,
    tach_nguon_sai_so,
)
from src.thuat_toan import chay_thuat_toan
from scripts.thi_nghiem_thao_anh import (
    CAU_HINH_MAC_DINH,
    COT_DO_PHUC_TAP,
    COT_TACH_SAI_SO,
    COT_TN_NGHICH,
    MAU_PHUONG_AN,
    NHAN_HIEN_THI,
    PHUONG_AN_CHUAN_NHOM,
    PHUONG_AN_THAO_ANH,
    _tinh_yerr_log,
    _tron_cau_hinh,
    chay_quet_tol,
    chay_ridge_normal_vs_svd,
    ghi_csv,
    tong_hop_vong_lap_theo_kappa,
    ve_hinh_tach_sai_so,
    ve_hinh_thi_nghiem_nghich_cg,
    ve_hinh_vong_lap_theo_kappa,
)
 
# --- Tích hợp mềm phần Nguyễn Thị Thu Hiền (tự kích hoạt khi Hiền bổ sung) ---
try:
    from src.bai_toan import tao_logistic_l2  # type: ignore[attr-defined]
except ImportError:
    tao_logistic_l2 = None
 
try:
    from src.do_dac import (  # type: ignore[attr-defined]
        do_thoi_gian_va_bo_nho as _do_tg_bn_hien,
        khoang_tin_cay_bootstrap as _ktc_boot_hien,
        khoang_tin_cay_t as _ktc_t_hien,
        luu_thong_tin_moi_truong as _luu_env_hien,
    )
except ImportError:
    _do_tg_bn_hien = None
    _ktc_boot_hien = None
    _ktc_t_hien = None
    _luu_env_hien = None
 
 
COT_KET_QUA_BAT_BUOC = [
    "phuong_an",
    "bai_toan",
    "kich_co",
    "sai_so",
    "thoi_gian_s",
    "bo_nho_byte",
    "ghi_chu",
]
 
COT_CHI_TIET = [
    "loai_tn",
    "nhan_tham_so",
    "phuong_an",
    "nguoi_phu_trach",
    "bai_toan",
    "kich_co",
    "seed",
    "kappa",
    "tol",
    "so_vong_lap",
    "hoi_tu",
    "chuan_grad_cuoi",
    "sai_so_tong",
    "thoi_gian_s",
    "thoi_gian_moi_vong_s",
    "bo_nho_byte",
    "bo_nho_bai_toan_byte",
]
 
COT_KHOANG_TIN_CAY = [
    "loai_tn",
    "bai_toan",
    "kich_co",
    "nhan_tham_so",
    "kappa_tb",
    "phuong_an",
    "chi_so",
    "trung_binh",
    "do_lech_chuan",
    "ci_t_thap",
    "ci_t_cao",
    "ci_boot_thap",
    "ci_boot_cao",
    "n_mau",
    "ty_le_hoi_tu",
    "gia_dinh",
]
 
 
# ============================================================
# Hàm dự phòng (tự chuyển sang bản của Thu Hiền khi src/do_dac.py có đủ)
# ============================================================
 
 
def do_thoi_gian_va_bo_nho(ham_chay: Callable[[], Any]) -> tuple[Any, float, int]:
    """Đo thời gian thực tách riêng khỏi tracemalloc."""
    if _do_tg_bn_hien is not None:
        return _do_tg_bn_hien(ham_chay)
    t0 = time.perf_counter()
    kq = ham_chay()
    thoi_gian_s = time.perf_counter() - t0
 
    tracemalloc.start()
    _ = ham_chay()
    _, peak_byte = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return kq, float(thoi_gian_s), int(peak_byte)
 
 
def khoang_tin_cay_t(
    gia_tri: list[float] | np.ndarray,
    muc_tin_cay: float = 0.95,
) -> dict[str, float | int]:
    """Khoảng tin cậy Student-t cho trung bình mẫu (dùng chung chuẩn dict với do_dac.py)."""
    if _ktc_t_hien is not None:
        res = _ktc_t_hien(gia_tri, muc_tin_cay=muc_tin_cay)
        if isinstance(res, dict):
            return res
        tb, lo, hi = res
        return {
            "trung_binh": float(tb),
            "do_lech_chuan": float("nan"),
            "ci_thap": float(lo),
            "ci_cao": float(hi),
            "n_mau": int(np.sum(np.isfinite(np.asarray(gia_tri, dtype=np.float64)))),
        }
    arr = np.asarray(gia_tri, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "trung_binh": float("nan"),
            "do_lech_chuan": float("nan"),
            "ci_thap": float("nan"),
            "ci_cao": float("nan"),
            "n_mau": 0,
        }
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
    """Khoảng tin cậy phi tham số bằng percentile bootstrap."""
    if _ktc_boot_hien is not None:
        return _ktc_boot_hien(gia_tri, seed=seed, n_boot=n_boot, muc_tin_cay=muc_tin_cay)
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
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(lo), float(hi)
 
 
def luu_thong_tin_moi_truong(duong_dan: Path) -> None:
    if _luu_env_hien is not None:
        _luu_env_hien(duong_dan)
        return
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pyyaml": yaml.__version__,
        "matplotlib": matplotlib.__version__,
        "blas_threads": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
        },
        "cg_linear_fn": "scipy.sparse.linalg.cg",
        "cg_nonlinear_fn": "scipy.optimize.minimize(method='CG')",
        "lbfgs_fn": "scipy.optimize.minimize(method='L-BFGS-B')",
    }
    duong_dan.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
 
 
# ============================================================
# Kiểm tra cấu hình & tự phát hiện mô-đun đã cài đặt
# ============================================================
 
 
def _chuan_hoa_duong_dan(duong_dan_str: str) -> Path:
    p = Path(duong_dan_str)
    return p if p.is_absolute() else ROOT_DIR / p
 
 
def kiem_tra_cau_hinh(cfg: dict[str, Any]) -> None:
    """Kiểm tra khóa bắt buộc trong config.yaml và cảnh báo sớm nếu thiếu cỡ mẫu."""
    khoa_goc = (
        "chay_chung",
        "phan_cong",
        "tham_so_thuat_toan",
        "thi_nghiem_chinh",
        "thi_nghiem_nghich",
    )
    thieu = [k for k in khoa_goc if k not in cfg]
    if thieu:
        raise KeyError(f"config.yaml thiếu mục bắt buộc: {thieu}")
 
    thieu_pc = [pa for pa in PHUONG_AN_CHUAN_NHOM if pa not in cfg["phan_cong"]]
    if thieu_pc:
        raise KeyError(f"phan_cong trong config.yaml thiếu phương án: {thieu_pc}")
 
    seeds = cfg["chay_chung"].get("seeds", [])
    if len(seeds) < 1:
        raise ValueError("chay_chung.seeds phải có ít nhất 1 hạt giống.")
    if len(seeds) < 5:
        print(f"[CẢNH BÁO] Chỉ có {len(seeds)} seeds (khuyến nghị >= 5 để tính khoảng tin cậy).")
 
    n_list = cfg["thi_nghiem_chinh"].get("n_list", [])
    if len(n_list) < 4:
        print(f"[CẢNH BÁO] n_list chỉ có {len(n_list)} kích cỡ (khuyến nghị >= 4 để hồi quy bậc).")
 
 
def phat_hien_phuong_an_kha_dung(cfg_tt: dict[str, Any]) -> list[str]:
    """Tự kiểm tra những phương án nào đã đăng ký trong chay_thuat_toan()."""
    bt_thu = tao_bac_hai_tuy_chinh(np.eye(2), np.array([1.0, 1.0]), x0=np.zeros(2))
    kha_dung: list[str] = []
    chua_co: list[str] = []
    for pa in PHUONG_AN_CHUAN_NHOM:
        try:
            _ = chay_thuat_toan(pa, bt_thu, tol=1e-6, max_iter=0, params=cfg_tt)
            kha_dung.append(pa)
        except ValueError:
            chua_co.append(pa)
    if chua_co:
        print(
            f"[CHỜ GHÉP] Các phương án chưa đăng ký trong src/thuat_toan.py: {chua_co} "
            f"-> tạm chạy {kha_dung}."
        )
    return kha_dung
 
 
# ============================================================
# Chạy thực nghiệm chính & thí nghiệm nghịch
# ============================================================
 
 
def thuc_hien_mot_run(
    loai_tn: str,
    nhan_tham_so: str,
    phuong_an: str,
    bai_toan: BaiToan,
    seed: int,
    cfg: dict[str, Any],
    max_iter: int,
    tol_override: float | None = None,
    params_override: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    tol = float(cfg["chay_chung"]["tol"] if tol_override is None else tol_override)
    cfg_tt = cfg["tham_so_thuat_toan"] if params_override is None else params_override
    nguoi_pt = str(cfg["phan_cong"].get(phuong_an, "ChuaPhanCong"))
 
    kq, t_s, mem_b = do_thoi_gian_va_bo_nho(
        lambda: chay_thuat_toan(phuong_an, bai_toan, tol=tol, max_iter=max_iter, params=cfg_tt)
    )
    nguon = tach_nguon_sai_so(bai_toan, kq)
    t_moi_vong = t_s / kq.so_vong_lap if kq.so_vong_lap > 0 else float("nan")
 
    # Chuẩn hóa khóa phu_trach=... khớp với report/phan_cong.md
    ghi_chu = (
        f"phu_trach={nguoi_pt};loai_tn={loai_tn};tham_so={nhan_tham_so};"
        f"seed={seed};kappa={bai_toan.kappa:.4g};iter={kq.so_vong_lap};hoi_tu={kq.hoi_tu}"
    )
    if kq.ghi_chu_them:
        ghi_chu = f"{ghi_chu};{kq.ghi_chu_them}"
    if bai_toan.ghi_chu_them:
        ghi_chu = f"{ghi_chu};{bai_toan.ghi_chu_them}"
 
    row_kq = {
        "phuong_an": phuong_an,
        "bai_toan": bai_toan.ten,
        "kich_co": bai_toan.kich_co,
        "sai_so": f"{nguon['sai_so_tong']:.10e}",
        "thoi_gian_s": f"{t_s:.8f}",
        "bo_nho_byte": mem_b,
        "ghi_chu": ghi_chu,
    }
    row_ct = {
        "loai_tn": loai_tn,
        "nhan_tham_so": nhan_tham_so,
        "phuong_an": phuong_an,
        "nguoi_phu_trach": nguoi_pt,
        "bai_toan": bai_toan.ten,
        "kich_co": bai_toan.kich_co,
        "seed": seed,
        "kappa": bai_toan.kappa,
        "tol": tol,
        "so_vong_lap": kq.so_vong_lap,
        "hoi_tu": int(kq.hoi_tu),
        "chuan_grad_cuoi": kq.grad_norm_cuoi,
        "sai_so_tong": nguon["sai_so_tong"],
        "thoi_gian_s": t_s,
        "thoi_gian_moi_vong_s": t_moi_vong,
        "bo_nho_byte": mem_b,
        "bo_nho_bai_toan_byte": bai_toan.bo_nho_bai_toan_byte,
    }
    row_ss = {
        "loai_tn": loai_tn,
        "nhan_tham_so": nhan_tham_so,
        "phuong_an": phuong_an,
        "bai_toan": bai_toan.ten,
        "kich_co": bai_toan.kich_co,
        "seed": seed,
        "kappa": bai_toan.kappa,
        "tol": tol,
        "so_vong_lap": kq.so_vong_lap,
        "hoi_tu": int(kq.hoi_tu),
        "chuan_grad_cuoi": kq.grad_norm_cuoi,
        **nguon,
    }
    return row_kq, row_ct, row_ss
 
 
def _tao_dong_ket_qua_tach_sai_so(r: dict[str, Any]) -> dict[str, Any]:
    """Đổi một dòng quét tol / Ridge so với SVD sang 7 cột bắt buộc của ket_qua.csv.
 
    Hai thí nghiệm này chỉ tách nguồn sai số, không đo chi phí, nên cột thời gian và
    bộ nhớ để trống (chi phí của cùng thuật toán đã có ở các dòng quet_kappa, quet_n).
    """
    ghi_chu = (
        f"phu_trach=NguyenThaoAnh;loai_tn={r['loai_tn']};tham_so={r['nhan_tham_so']};"
        f"seed={r['seed']};kappa={r['kappa']:.4g}"
    )
    if r["loai_tn"] == "ridge_normal_vs_svd":
        ghi_chu += ";sai_so=nghiem_phuong_trinh_chuan_so_voi_SVD"
    else:
        ghi_chu += f";iter={r['so_vong_lap']};hoi_tu={bool(r['hoi_tu'])}"
    return {
        "phuong_an": r["phuong_an"],
        "bai_toan": r["bai_toan"],
        "kich_co": r["kich_co"],
        "sai_so": f"{r['sai_so_tong']:.10e}",
        "thoi_gian_s": "",
        "bo_nho_byte": "",
        "ghi_chu": f"{ghi_chu};khong_do_chi_phi",
    }
 
 
def _tao_dong_tn_nghich(
    nhom_tn: str,
    rc: dict[str, Any],
    rs: dict[str, Any],
) -> dict[str, Any]:
    vuot_n = int(rc["so_vong_lap"] > rc["kich_co"]) if nhom_tn == "cg_mat_truc_giao" else 0
    return {
        "nhom_tn": nhom_tn,
        "nhan_tham_so": rc["nhan_tham_so"],
        "phuong_an": rc["phuong_an"],
        "bai_toan": rc["bai_toan"],
        "kich_co": rc["kich_co"],
        "seed": rc["seed"],
        "kappa": rc["kappa"],
        "tol": rc["tol"],
        "so_vong_lap": rc["so_vong_lap"],
        "hoi_tu": rc["hoi_tu"],
        "vuot_nguong_n": vuot_n,
        "sai_so_tong": rs["sai_so_tong"],
        "sai_so_toi_uu": rs["sai_so_toi_uu"],
        "sai_so_lam_tron": rs["sai_so_lam_tron"],
        "phan_du_tuong_doi": rs["phan_du_tuong_doi"],
        "can_tren_dieu_kien": rs["can_tren_dieu_kien"],
        "san_lam_tron_ly_thuyet": rs["san_lam_tron_ly_thuyet"],
        "chuan_grad_cuoi": rc["chuan_grad_cuoi"],
        "thoi_gian_s": rc["thoi_gian_s"],
        "bo_nho_byte": rc["bo_nho_byte"],
    }
 
 
def chay_thuc_nghiem(
    cfg: dict[str, Any],
    phuong_an_list: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    seeds: list[int] = [int(s) for s in cfg["chay_chung"]["seeds"]]
    max_iter_k = int(cfg["chay_chung"]["max_iter_quet_kappa"])
    max_iter_n = int(cfg["chay_chung"]["max_iter_quet_n"])
 
    cfg_chinh = cfg["thi_nghiem_chinh"]
    cfg_cum = cfg_chinh["gom_cum"]
    cfg_ridge = cfg_chinh["ridge"]
    cfg_log = cfg_chinh.get("logistic", {})
    cfg_nghich = cfg["thi_nghiem_nghich"]
 
    n_mac_dinh = int(cfg_chinh["n_mac_dinh"])
    kappa_n = float(cfg_chinh["kappa_khi_quet_n"])
    rho_quet_n = float(cfg_ridge.get("rho_khi_quet_n", cfg_ridge["tuong_quan_rho"]))
    n_nghich = int(cfg_nghich["kich_thuoc_n"])
    max_iter_cg_on_dinh = int(cfg_nghich["max_iter_cg_on_dinh"])
    tol_cg_on_dinh = float(cfg_nghich.get("tol_cg_on_dinh", cfg["chay_chung"]["tol"]))
 
    co_logistic = tao_logistic_l2 is not None and bool(cfg_log.get("lam_list"))
    if tao_logistic_l2 is None:
        print("[CHỜ GHÉP] src/bai_toan.py chưa có tao_logistic_l2() -> tạm bỏ qua họ logistic_l2.")
 
    cfg_nest_sai = cfg_nghich.get("nesterov_sai_mu")
    co_nest_sai = ("nesterov" in phuong_an_list) and isinstance(cfg_nest_sai, dict)
 
    ket_qua_rows: list[dict[str, Any]] = []
    chi_tiet_rows: list[dict[str, Any]] = []
    tach_ss_rows: list[dict[str, Any]] = []
    tn_nghich_rows: list[dict[str, Any]] = []
 
    def ghi_nhan(
        loai_tn: str,
        nhan_tham_so: str,
        pa: str,
        bt: BaiToan,
        seed: int,
        max_iter: int,
        tol_override: float | None = None,
        params_override: dict[str, Any] | None = None,
        la_tn_nghich: bool = False,
    ) -> None:
        rk, rc, rs = thuc_hien_mot_run(
            loai_tn,
            nhan_tham_so,
            pa,
            bt,
            seed,
            cfg,
            max_iter,
            tol_override=tol_override,
            params_override=params_override,
        )
        ket_qua_rows.append(rk)
        chi_tiet_rows.append(rc)
        tach_ss_rows.append(rs)
        if la_tn_nghich:
            tn_nghich_rows.append(_tao_dong_tn_nghich(loai_tn, rc, rs))
 
    tong_seed = len(seeds)
    for idx, seed in enumerate(seeds, start=1):
        t_seed = time.perf_counter()
 
        # 1. Quét kappa trên bậc hai trải đều & gom cụm; quét lệch thang trên Ridge; quét lam trên Logistic L2
        for kappa in cfg_chinh["kappa_list"]:
            kf = float(kappa)
            nhan_k = f"kappa={kf:g}"
            bt_deu = tao_bac_hai_trai_deu(n_mac_dinh, kf, seed, xoay_truc=True)
            bt_cum = tao_bac_hai_gom_cum(
                n_mac_dinh,
                kf,
                seed,
                so_tri_rieng_lon=int(cfg_cum["so_tri_rieng_lon"]),
                do_nhieu_cum=float(cfg_cum["do_nhieu_cum"]),
            )
            for bt in (bt_deu, bt_cum):
                for pa in phuong_an_list:
                    ghi_nhan("quet_kappa", nhan_k, pa, bt, seed, max_iter_k)
 
        for scale in cfg_ridge["do_lech_thang_list"]:
            sf = float(scale)
            bt_ridge = tao_ridge_lech_thang(
                n=n_mac_dinh,
                seed=seed,
                m_ratio=float(cfg_ridge["m_ratio"]),
                lam=float(cfg_ridge["lam"]),
                rho=float(cfg_ridge["tuong_quan_rho"]),
                do_lech_thang=sf,
                nhieu_std=float(cfg_ridge["nhieu_std"]),
            )
            for pa in phuong_an_list:
                ghi_nhan("quet_kappa", f"lech_thang={sf:g}", pa, bt_ridge, seed, max_iter_k)
 
        if co_logistic and tao_logistic_l2 is not None:
            for lam_v in cfg_log["lam_list"]:
                lf = float(lam_v)
                bt_log = tao_logistic_l2(
                    n=n_mac_dinh,
                    seed=seed,
                    m_ratio=float(cfg_log.get("m_ratio", 2.0)),
                    lam=lf,
                    rho=float(cfg_log.get("tuong_quan_rho", 0.9)),
                    do_lech_thang=float(cfg_log.get("do_lech_thang_mac_dinh", 10.0)),
                    newton_tol=float(cfg_log.get("newton_tol", 1.0e-12)),
                )
                for pa in phuong_an_list:
                    ghi_nhan("quet_kappa", f"lam={lf:g}", pa, bt_log, seed, max_iter_k)
 
        # 2. Quét kích cỡ n (đo độ phức tạp thời gian & bộ nhớ theo >= 4 kích cỡ)
        for n_raw in cfg_chinh["n_list"]:
            ni = int(n_raw)
            nhan_n = f"n={ni}"
            bt_deu_n = tao_bac_hai_trai_deu(ni, kappa_n, seed, xoay_truc=True)
            bt_ridge_n = tao_ridge_lech_thang(
                n=ni,
                seed=seed,
                m_ratio=float(cfg_ridge["m_ratio"]),
                lam=float(cfg_ridge["lam"]),
                rho=rho_quet_n,
                do_lech_thang=float(cfg_ridge["do_lech_thang_mac_dinh"]),
                nhieu_std=float(cfg_ridge["nhieu_std"]),
            )
            for bt in (bt_deu_n, bt_ridge_n):
                for pa in phuong_an_list:
                    ghi_nhan("quet_n", nhan_n, pa, bt, seed, max_iter_n)
 
        # 3. Thí nghiệm nghịch 1 (C16, C17): CG mất trực giao & dừng sớm ảo ở kappa lớn
        if "cg" in phuong_an_list:
            for k_cg in cfg_nghich["kappa_cg_on_dinh"]:
                kf = float(k_cg)
                bt_cg = tao_bac_hai_trai_deu(n_nghich, kf, seed, xoay_truc=True)
                ghi_nhan(
                    "cg_mat_truc_giao",
                    f"kappa={kf:g}",
                    "cg",
                    bt_cg,
                    seed,
                    max_iter_cg_on_dinh,
                    tol_override=tol_cg_on_dinh,
                    la_tn_nghich=True,
                )
 
        # 4. Thí nghiệm nghịch 2 (Thu Hiền): Nesterov khi ước lượng sai mu
        if co_nest_sai and cfg_nest_sai is not None:
            k_ns = float(cfg_nest_sai["kappa"])
            max_iter_ns = int(cfg_nest_sai.get("max_iter", 20000))
            bt_ns = tao_bac_hai_trai_deu(n_nghich, k_ns, seed, xoay_truc=True)
            for mult in cfg_nest_sai["he_so_mu"]:
                mf = float(mult)
                params_ns = {
                    **cfg["tham_so_thuat_toan"],
                    "nesterov": {
                        **cfg["tham_so_thuat_toan"].get("nesterov", {}),
                        "che_do_mu": "dung" if np.isclose(mf, 1.0) else "nhan_he_so",
                        "he_so_mu": mf,
                    },
                }
                ghi_nhan(
                    "nesterov_sai_mu",
                    f"he_so_mu={mf:g}",
                    "nesterov",
                    bt_ns,
                    seed,
                    max_iter_ns,
                    params_override=params_ns,
                    la_tn_nghich=True,
                )
 
        print(f"  [{idx}/{tong_seed}] Hoàn tất seed={seed} ({time.perf_counter() - t_seed:.2f}s)")
 
    return ket_qua_rows, chi_tiet_rows, tach_ss_rows, tn_nghich_rows
 
 
def chay_so_sanh_kappa_lon(cfg, phuong_an_list):
    """Chạy cả 4 thuật toán, cùng tiêu chuẩn dừng, trên kappa rất lớn."""
    cfg_nghich = cfg["thi_nghiem_nghich"]
    cfg_ss = cfg_nghich["so_sanh_kappa_lon"]
    ket_qua, chi_tiet = [], []
    for seed in cfg["chay_chung"]["seeds"]:
        for kappa in cfg_ss["kappa"]:
            kf = float(kappa)
            bt = tao_bac_hai_trai_deu(int(cfg_nghich["kich_thuoc_n"]), kf, int(seed), xoay_truc=True)
            for pa in phuong_an_list:
                rk, rc, _ = thuc_hien_mot_run(
                    "so_sanh_kappa_lon", f"kappa={kf:g}", pa, bt, int(seed), cfg, int(cfg_ss["max_iter"])
                )
                ket_qua.append(rk)
                chi_tiet.append(rc)
    return ket_qua, chi_tiet
 
 
# ============================================================
# Tổng hợp độ phức tạp & khoảng tin cậy
# ============================================================
 
 
def tong_hop_do_phuc_tap(
    chi_tiet_rows: list[dict[str, Any]],
    phuong_an_list: list[str],
) -> list[dict[str, Any]]:
    # Phần 1: Độ dốc số vòng lặp theo kappa (tái sử dụng hàm C15 của Thảo Anh)
    rows = tong_hop_vong_lap_theo_kappa(chi_tiet_rows, phuong_an_list=phuong_an_list)
 
    # Bổ sung cho logistic_l2 nếu đã có trong chi_tiet_rows
    for pa in phuong_an_list:
        tap_log = [
            r
            for r in chi_tiet_rows
            if r["loai_tn"] == "quet_kappa" and r["bai_toan"] == "logistic_l2" and r["phuong_an"] == pa
        ]
        if not tap_log:
            continue
        xs = [float(r["kappa"]) for r in tap_log]
        ys = [float(r["so_vong_lap"]) for r in tap_log]
        hts = [bool(int(r["hoi_tu"]) == 1 and int(r["so_vong_lap"]) > 0) for r in tap_log]
        reg = hoi_quy_log_log_co_loc(xs, ys, hts)
        rows.append(
            {
                "dai_luong": "vong_lap_theo_kappa",
                "bai_toan": "logistic_l2",
                "phuong_an": pa,
                "bac_ly_thuyet": float("nan"),
                **reg,
            }
        )
 
    # Phần 2: Độ dốc thời gian, thời gian/vòng lặp, bộ nhớ làm việc và bộ nhớ bài toán theo n
    for ten_bt in ("bac_hai_trai_deu", "ridge_lech_thang"):
        nhom_mem_bt: dict[int, list[float]] = defaultdict(list)
        for pa in phuong_an_list:
            tap_n = [
                r
                for r in chi_tiet_rows
                if r["loai_tn"] == "quet_n" and r["bai_toan"] == ten_bt and r["phuong_an"] == pa
            ]
            if not tap_n:
                continue
            nhom_t: dict[int, list[float]] = defaultdict(list)
            nhom_tv: dict[int, list[float]] = defaultdict(list)
            nhom_m: dict[int, list[float]] = defaultdict(list)
            nhom_ht: dict[int, list[bool]] = defaultdict(list)
            for r in tap_n:
                ni = int(r["kich_co"])
                ht = bool(int(r["hoi_tu"]) == 1)
                nhom_t[ni].append(float(r["thoi_gian_s"]))
                nhom_ht[ni].append(ht)
                if np.isfinite(r["thoi_gian_moi_vong_s"]) and float(r["thoi_gian_moi_vong_s"]) > 0.0:
                    nhom_tv[ni].append(float(r["thoi_gian_moi_vong_s"]))
                nhom_m[ni].append(float(r["bo_nho_byte"]))
                if pa == phuong_an_list[0]:
                    nhom_mem_bt[ni].append(float(r["bo_nho_bai_toan_byte"]))
 
            ns = sorted(nhom_t.keys())
            hts_n = [all(nhom_ht[n]) for n in ns]
            tong_diem = len(tap_n)
            so_bi_loc_tat_ca = sum(1 for r in tap_n if int(r["hoi_tu"]) != 1)
            ty_le_tat_ca = (tong_diem - so_bi_loc_tat_ca) / tong_diem if tong_diem > 0 else float("nan")
 
            reg_t = hoi_quy_log_log_co_loc(ns, [float(np.mean(nhom_t[n])) for n in ns], hts_n)
            reg_t["ty_le_hoi_tu"] = ty_le_tat_ca
            reg_t["so_diem_bi_loc"] = so_bi_loc_tat_ca
 
            ns_tv = sorted(nhom_tv.keys())
            reg_tv = hoi_quy_log_log_co_loc(
                ns_tv,
                [float(np.mean(nhom_tv[n])) for n in ns_tv],
                [True] * len(ns_tv),
            )
            reg_tv["ty_le_hoi_tu"] = ty_le_tat_ca
            reg_tv["so_diem_bi_loc"] = 0
 
            reg_m = hoi_quy_log_log_co_loc(
                ns,
                [float(np.mean(nhom_m[n])) for n in ns],
                [True] * len(ns),
            )
            reg_m["ty_le_hoi_tu"] = ty_le_tat_ca
            reg_m["so_diem_bi_loc"] = 0
 
            rows.append(
                {
                    "dai_luong": "thoi_gian_theo_n",
                    "bai_toan": ten_bt,
                    "phuong_an": pa,
                    "bac_ly_thuyet": 2.0,
                    **reg_t,
                }
            )
            rows.append(
                {
                    "dai_luong": "thoi_gian_moi_vong_theo_n",
                    "bai_toan": ten_bt,
                    "phuong_an": pa,
                    "bac_ly_thuyet": 2.0,
                    **reg_tv,
                }
            )
            rows.append(
                {
                    "dai_luong": "bo_nho_lam_viec_theo_n",
                    "bai_toan": ten_bt,
                    "phuong_an": pa,
                    "bac_ly_thuyet": 1.0,
                    **reg_m,
                }
            )
 
        if nhom_mem_bt:
            ns_bt = sorted(nhom_mem_bt.keys())
            reg_bt = hoi_quy_log_log_co_loc(
                ns_bt,
                [float(np.mean(nhom_mem_bt[n])) for n in ns_bt],
                [True] * len(ns_bt),
            )
            rows.append(
                {
                    "dai_luong": "bo_nho_bai_toan_theo_n",
                    "bai_toan": ten_bt,
                    "phuong_an": "du_lieu_bai_toan",
                    "bac_ly_thuyet": 2.0,
                    **reg_bt,
                }
            )
 
    return rows
 
 
def tong_hop_khoang_tin_cay(
    chi_tiet_rows: list[dict[str, Any]],
    muc_tin_cay: float,
    n_boot: int,
    boot_seed: int,
) -> list[dict[str, Any]]:
    """Gom nhóm theo nhãn tham số điều khiển để mọi cấu hình (kể cả Ridge) đủ toàn bộ seeds."""
    gom: dict[tuple[str, str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in chi_tiet_rows:
        key = (
            str(r["loai_tn"]),
            str(r["bai_toan"]),
            int(r["kich_co"]),
            str(r["nhan_tham_so"]),
            str(r["phuong_an"]),
        )
        gom[key].append(r)
 
    rows: list[dict[str, Any]] = []
    for (loai_tn, ten_bt, kich_co, nhan_ts, pa), ds in sorted(gom.items()):
        kappa_tb = float(np.mean([float(x["kappa"]) for x in ds]))
        ty_le_ht = float(np.mean([int(x["hoi_tu"]) for x in ds]))
        for chi_so in ("so_vong_lap", "sai_so_tong", "thoi_gian_s"):
            vals = [float(x[chi_so]) for x in ds]
            tk_t = khoang_tin_cay_t(vals, muc_tin_cay=muc_tin_cay)
            boot_lo, boot_hi = khoang_tin_cay_bootstrap(
                vals,
                seed=boot_seed,
                n_boot=n_boot,
                muc_tin_cay=muc_tin_cay,
            )
            rows.append(
                {
                    "loai_tn": loai_tn,
                    "bai_toan": ten_bt,
                    "kich_co": kich_co,
                    "nhan_tham_so": nhan_ts,
                    "kappa_tb": kappa_tb,
                    "phuong_an": pa,
                    "chi_so": chi_so,
                    "trung_binh": tk_t["trung_binh"],
                    "do_lech_chuan": tk_t["do_lech_chuan"],
                    "ci_t_thap": tk_t["ci_thap"],
                    "ci_t_cao": tk_t["ci_cao"],
                    "ci_boot_thap": boot_lo,
                    "ci_boot_cao": boot_hi,
                    "n_mau": tk_t["n_mau"],
                    "ty_le_hoi_tu": ty_le_ht,
                    "gia_dinh": "cac_seed_doc_lap_phan_phoi_gan_chuan_cho_Student_t",
                }
            )
    return rows
 
 
# ============================================================
# Vẽ biểu đồ phần chi phí theo n và các thí nghiệm bổ sung
# ============================================================
 
 
def ve_hinh_chi_phi_theo_n(
    chi_tiet_rows: list[dict[str, Any]],
    duong_dan: Path,
    phuong_an_list: list[str],
    muc_tin_cay: float = 0.95,
) -> None:
    """Xuất hinh_chi_phi_theo_n.png (2 hàng: Bậc hai trải đều & Ridge lệch thang)."""
    bai_toan_co_n = [
        bt
        for bt in ("bac_hai_trai_deu", "ridge_lech_thang")
        if any(r["loai_tn"] == "quet_n" and r["bai_toan"] == bt for r in chi_tiet_rows)
    ]
    if not bai_toan_co_n:
        return
 
    n_hang = len(bai_toan_co_n)
    fig, axes = plt.subplots(n_hang, 3, figsize=(15.5, 4.6 * n_hang), squeeze=False)
    tieu_de_bt = {
        "bac_hai_trai_deu": "Bậc hai trải đều",
        "ridge_lech_thang": "Ridge lệch thang",
    }
 
    for idx_r, ten_bt in enumerate(bai_toan_co_n):
        ax_tv, ax_t, ax_m = axes[idx_r]
        neo_tv: tuple[float, float] | None = None
        neo_m: tuple[float, float] | None = None
        nhom_mem_bt: dict[int, list[float]] = defaultdict(list)
 
        for pa in phuong_an_list:
            nhom_t: dict[int, list[float]] = defaultdict(list)
            nhom_tv: dict[int, list[float]] = defaultdict(list)
            nhom_m: dict[int, list[float]] = defaultdict(list)
            for r in chi_tiet_rows:
                if r["loai_tn"] == "quet_n" and r["bai_toan"] == ten_bt and r["phuong_an"] == pa:
                    ni = int(r["kich_co"])
                    if float(r["thoi_gian_s"]) > 0.0:
                        nhom_t[ni].append(float(r["thoi_gian_s"]))
                    if np.isfinite(r["thoi_gian_moi_vong_s"]) and float(r["thoi_gian_moi_vong_s"]) > 0.0:
                        nhom_tv[ni].append(float(r["thoi_gian_moi_vong_s"]))
                    if float(r["bo_nho_byte"]) > 0.0:
                        nhom_m[ni].append(float(r["bo_nho_byte"]))
                    if pa == phuong_an_list[0]:
                        nhom_mem_bt[ni].append(float(r["bo_nho_bai_toan_byte"]))
 
            mau = MAU_PHUONG_AN.get(pa, "#333333")
            nhan = NHAN_HIEN_THI.get(pa, pa)
 
            if nhom_tv:
                ns = sorted(nhom_tv.keys())
                ys = [float(np.mean(nhom_tv[n])) for n in ns]
                ax_tv.loglog(ns, ys, marker="o", color=mau, label=nhan)
                if pa == phuong_an_list[0]:
                    neo_tv = (float(ns[0]), ys[0])
 
            if nhom_t:
                ns = sorted(nhom_t.keys())
                tks = [khoang_tin_cay_t(nhom_t[n], muc_tin_cay=muc_tin_cay) for n in ns]
                ms = np.array([float(tk["trung_binh"]) for tk in tks])
                los = np.array([float(tk["ci_thap"]) for tk in tks])
                his = np.array([float(tk["ci_cao"]) for tk in tks])
                ax_t.errorbar(ns, ms, yerr=_tinh_yerr_log(ms, los, his), marker="o", color=mau, capsize=3, label=nhan)
                ax_t.set_xscale("log")
                ax_t.set_yscale("log")
 
            if nhom_m:
                ns = sorted(nhom_m.keys())
                ys_m = [float(np.mean(nhom_m[n])) for n in ns]
                ax_m.loglog(ns, ys_m, marker="s", color=mau, label=f"{nhan} (làm việc)")
                if pa == phuong_an_list[0]:
                    neo_m = (float(ns[0]), ys_m[0])
 
        if nhom_mem_bt:
            ns_bt = sorted(nhom_mem_bt.keys())
            ax_m.loglog(
                ns_bt,
                [float(np.mean(nhom_mem_bt[n])) for n in ns_bt],
                linestyle="--",
                marker="^",
                color="black",
                label="Dữ liệu bài toán",
            )
            n_ref = np.geomspace(ns_bt[0], ns_bt[-1], 20)
            if neo_tv is not None:
                ax_tv.loglog(n_ref, neo_tv[1] * (n_ref / neo_tv[0]) ** 2.0, ":", color="#444444", label=r"Tham chiếu $\propto n^2$")
            if neo_m is not None:
                ax_m.loglog(n_ref, neo_m[1] * (n_ref / neo_m[0]) ** 1.0, ":", color="#666666", label=r"Tham chiếu $\propto n$")
 
        ax_tv.set_title(f"{tieu_de_bt[ten_bt]} — Thời gian/vòng lặp")
        ax_tv.set_ylabel("Thời gian/vòng lặp (s)")
        ax_t.set_title(f"{tieu_de_bt[ten_bt]} — Tổng thời gian (KTC 95%)")
        ax_t.set_ylabel("Tổng thời gian (s)")
        ax_m.set_title(f"{tieu_de_bt[ten_bt]} — Bộ nhớ đỉnh")
        ax_m.set_ylabel("Bộ nhớ (byte)")
        for ax in (ax_tv, ax_t, ax_m):
            ax.set_xlabel("Kích cỡ n")
            ax.grid(True, which="both", linestyle="--", alpha=0.35)
            ax.legend(fontsize=7.8, loc="best")
 
    fig.tight_layout()
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(duong_dan, dpi=160)
    plt.close(fig)
 
 
def ve_hinh_tn_nghich_nesterov(
    tn_nghich_rows: list[dict[str, Any]],
    duong_dan: Path,
) -> None:
    """Vẽ bổ sung hinh_tn_nghich_nesterov.png khi Thu Hiền ghép nhánh nesterov_sai_mu."""
    tap_ns = [r for r in tn_nghich_rows if r["nhom_tn"] == "nesterov_sai_mu"]
    if not tap_ns:
        return
    nhom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in tap_ns:
        nhom[str(r["nhan_tham_so"])].append(r)
 
    nhan_list = sorted(nhom.keys(), key=lambda s: float(s.split("=")[1]))
    means = [float(np.mean([float(x["so_vong_lap"]) for x in nhom[nh]])) for nh in nhan_list]
    hts = [float(np.mean([int(x["hoi_tu"]) for x in nhom[nh]])) * 100.0 for nh in nhan_list]
 
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    bars = ax.bar(nhan_list, means, color=[MAU_PHUONG_AN["nesterov"] if h >= 99.9 else "#d62728" for h in hts])
    ax.set_ylim(0.0, 1.15 * max(means))
    for bar, m_val, h_val in zip(bars, means, hts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            m_val,
            f"{m_val:.0f}\n({h_val:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_ylabel("Số vòng lặp TB (trong ngoặc: % hội tụ)")
    ax.set_xlabel(r"Hệ số ước lượng sai $\hat{\mu} / \mu$")
    ax.set_title(r"TN nghịch Nesterov: nhạy cảm khi ước lượng sai $\mu$")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(duong_dan, dpi=160)
    plt.close(fig)
 
 
def ve_hinh_logistic_l2(
    chi_tiet_rows: list[dict[str, Any]],
    duong_dan: Path,
    phuong_an_list: list[str],
    muc_tin_cay: float = 0.95,
) -> None:
    """Vẽ riêng hinh_logistic_l2.png khi Thu Hiền bổ sung tao_logistic_l2()."""
    tap_log = [r for r in chi_tiet_rows if r["loai_tn"] == "quet_kappa" and r["bai_toan"] == "logistic_l2"]
    if not tap_log:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    for pa in phuong_an_list:
        nhom: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in tap_log:
            if r["phuong_an"] == pa and int(r["so_vong_lap"]) > 0:
                nhom[str(r["nhan_tham_so"])].append(r)
        if not nhom:
            continue
        diem = []
        for ds in nhom.values():
            k_tb = float(np.mean([float(x["kappa"]) for x in ds]))
            tk_it = khoang_tin_cay_t([float(x["so_vong_lap"]) for x in ds], muc_tin_cay=muc_tin_cay)
            tk_t = khoang_tin_cay_t([float(x["thoi_gian_s"]) for x in ds], muc_tin_cay=muc_tin_cay)
            diem.append((k_tb, tk_it, tk_t))
        diem.sort(key=lambda item: item[0])
        ks = np.array([d[0] for d in diem], dtype=np.float64)
        mau = MAU_PHUONG_AN.get(pa, "#333333")
        nhan = NHAN_HIEN_THI.get(pa, pa)
 
        it_m = np.array([float(d[1]["trung_binh"]) for d in diem])
        it_lo = np.array([float(d[1]["ci_thap"]) for d in diem])
        it_hi = np.array([float(d[1]["ci_cao"]) for d in diem])
        axes[0].errorbar(ks, it_m, yerr=_tinh_yerr_log(it_m, it_lo, it_hi), marker="o", color=mau, capsize=3, label=nhan)
 
        t_m = np.array([float(d[2]["trung_binh"]) for d in diem])
        t_lo = np.array([float(d[2]["ci_thap"]) for d in diem])
        t_hi = np.array([float(d[2]["ci_cao"]) for d in diem])
        axes[1].errorbar(ks, t_m, yerr=_tinh_yerr_log(t_m, t_lo, t_hi), marker="s", color=mau, capsize=3, label=nhan)
 
    axes[0].set_title("Logistic L2: số vòng lặp theo kappa (KTC 95%)")
    axes[0].set_ylabel("Số vòng lặp TB")
    axes[1].set_title("Logistic L2: thời gian chạy theo kappa (KTC 95%)")
    axes[1].set_ylabel("Thời gian (s)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Số điều kiện $\kappa$ (ước lượng từ Hessian)")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.2, loc="best")
    fig.tight_layout()
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(duong_dan, dpi=160)
    plt.close(fig)
 
 
def in_tom_tat(
    ket_qua_rows: list[dict[str, Any]],
    chi_tiet_rows: list[dict[str, Any]],
    do_phuc_tap_rows: list[dict[str, Any]],
    phuong_an_list: list[str],
    tong_thoi_gian_s: float,
    out_dir: Path,
) -> None:
    print(f"\nHoàn tất sau {tong_thoi_gian_s:.2f}s | {len(ket_qua_rows)} lượt chạy -> {out_dir}")
    print("Tóm tắt quét kappa (bac_hai_trai_deu):")
    for pa in phuong_an_list:
        ds = [
            r
            for r in chi_tiet_rows
            if r["loai_tn"] == "quet_kappa" and r["bai_toan"] == "bac_hai_trai_deu" and r["phuong_an"] == pa
        ]
        if not ds:
            continue
        so_ht = sum(int(r["hoi_tu"]) for r in ds)
        doc_row = next(
            (
                d
                for d in do_phuc_tap_rows
                if d["dai_luong"] == "vong_lap_theo_kappa"
                and d["bai_toan"] == "bac_hai_trai_deu"
                and d["phuong_an"] == pa
            ),
            None,
        )
        if doc_row and np.isfinite(doc_row["do_doc"]):
            doc_str = f"{doc_row['do_doc']:.3f} (R^2={doc_row['r2']:.3f}, lọc={doc_row['so_diem_bi_loc']})"
        else:
            doc_str = "N/A"
        print(f"  - {pa:10s}: {so_ht:2d}/{len(ds):2d} hội tụ | độ dốc vòng lặp theo kappa = {doc_str}")
 
 
# ============================================================
# Điểm vào chính
# ============================================================
 
 
def main() -> None:
    t_bat_dau = time.perf_counter()
    parser = argparse.ArgumentParser(description="Chạy toàn bộ thí nghiệm đề tài B1 (Nhóm 05).")
    parser.add_argument("--config", type=str, default="config.yaml", help="Đường dẫn tới tệp config.yaml")
    parser.add_argument("--chi-bo-sung", action="store_true", help="Chỉ chạy so sánh kappa lớn.")
    args = parser.parse_args()
 
    cfg_path = _chuan_hoa_duong_dan(args.config)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg_raw = yaml.safe_load(f) or {}
    cfg = _tron_cau_hinh(CAU_HINH_MAC_DINH, cfg_raw)
    kiem_tra_cau_hinh(cfg)
 
    out_dir = _chuan_hoa_duong_dan(str(cfg["chay_chung"]["ket_qua_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)
 
    seeds = [int(s) for s in cfg["chay_chung"]["seeds"]]
    muc_tin_cay = float(cfg["chay_chung"].get("muc_tin_cay", 0.95))
    n_boot = int(cfg["chay_chung"].get("bootstrap_lap", 2000))
 
    phuong_an_list = phat_hien_phuong_an_kha_dung(cfg["tham_so_thuat_toan"])
    if not phuong_an_list:
        raise RuntimeError("Không tìm thấy thuật toán nào khả dụng trong src/thuat_toan.py.")
 
    if args.chi_bo_sung:
        kq_lon, ct_lon = chay_so_sanh_kappa_lon(cfg, phuong_an_list)
        with (out_dir / "ket_qua.csv").open(encoding="utf-8", newline="") as f:
            cu = [r for r in csv.DictReader(f) if "so_sanh_kappa_lon" not in r["ghi_chu"]]
        ghi_csv(out_dir / "ket_qua.csv", cu + kq_lon, COT_KET_QUA_BAT_BUOC)
        ghi_csv(out_dir / "so_sanh_kappa_lon.csv", ct_lon, COT_CHI_TIET)
        print(f"Đã thêm {len(kq_lon)} dòng so sánh kappa lớn -> {out_dir}")
        return
 
    print(f"Bắt đầu chạy thực nghiệm B1 ({len(seeds)} seeds, {phuong_an_list}) từ {cfg_path.name}...")
    ket_qua_rows, chi_tiet_rows, tach_ss_kappa_n, tn_nghich_rows = chay_thuc_nghiem(cfg, phuong_an_list)
 
    # Cụm phân tích C13 của Thảo Anh (tái sử dụng từ scripts/thi_nghiem_thao_anh.py)
    pa_tach_tol = [pa for pa in PHUONG_AN_THAO_ANH if pa in phuong_an_list] or phuong_an_list
    print(f"Chạy quét tol và Ridge X^T X vs SVD ({pa_tach_tol})...")
    tach_ss_tol = chay_quet_tol(cfg, phuong_an_list=pa_tach_tol)
    tach_ss_ridge_ext = chay_ridge_normal_vs_svd(cfg)
    tach_ss_all = tach_ss_kappa_n + tach_ss_tol + tach_ss_ridge_ext
 
    # Nối vào cuối để ket_qua.csv chứa mọi số liệu đo được (mục 5.3 của đề)
    ket_qua_rows += [_tao_dong_ket_qua_tach_sai_so(r) for r in tach_ss_tol + tach_ss_ridge_ext]
 
    kq_lon, ct_lon = chay_so_sanh_kappa_lon(cfg, phuong_an_list)
    ket_qua_rows += kq_lon
    ghi_csv(out_dir / "so_sanh_kappa_lon.csv", ct_lon, COT_CHI_TIET)
 
    # Tổng hợp độ phức tạp & khoảng tin cậy
    do_phuc_tap_rows = tong_hop_do_phuc_tap(chi_tiet_rows, phuong_an_list=phuong_an_list)
    kci_rows = tong_hop_khoang_tin_cay(
        chi_tiet_rows,
        muc_tin_cay=muc_tin_cay,
        n_boot=n_boot,
        boot_seed=seeds[0] + 1000,
    )
 
    # Ghi toàn bộ CSV và env_info.json
    ghi_csv(out_dir / "ket_qua.csv", ket_qua_rows, COT_KET_QUA_BAT_BUOC)
    ghi_csv(out_dir / "chi_tiet_thuc_nghiem.csv", chi_tiet_rows, COT_CHI_TIET)
    ghi_csv(out_dir / "tach_sai_so.csv", tach_ss_all, COT_TACH_SAI_SO)
    ghi_csv(out_dir / "do_phuc_tap.csv", do_phuc_tap_rows, COT_DO_PHUC_TAP)
    ghi_csv(out_dir / "khoang_tin_cay.csv", kci_rows, COT_KHOANG_TIN_CAY)
    ghi_csv(out_dir / "thi_nghiem_nghich.csv", tn_nghich_rows, COT_TN_NGHICH)
    luu_thong_tin_moi_truong(out_dir / "env_info.json")
 
    # Vẽ toàn bộ biểu đồ PNG
    ve_hinh_vong_lap_theo_kappa(
        chi_tiet_rows,
        out_dir / "hinh_vong_lap_theo_kappa.png",
        do_phuc_tap_rows=do_phuc_tap_rows,
        muc_tin_cay=muc_tin_cay,
        phuong_an_list=phuong_an_list,
    )
    ve_hinh_chi_phi_theo_n(
        chi_tiet_rows,
        out_dir / "hinh_chi_phi_theo_n.png",
        phuong_an_list=phuong_an_list,
        muc_tin_cay=muc_tin_cay,
    )
    ve_hinh_tach_sai_so(tach_ss_all, out_dir / "hinh_tach_sai_so.png")
    ve_hinh_thi_nghiem_nghich_cg(
        tn_nghich_rows,
        out_dir / "hinh_thi_nghiem_nghich.png",
        muc_tin_cay=muc_tin_cay,
    )
    ve_hinh_tn_nghich_nesterov(tn_nghich_rows, out_dir / "hinh_tn_nghich_nesterov.png")
    ve_hinh_logistic_l2(
        chi_tiet_rows,
        out_dir / "hinh_logistic_l2.png",
        phuong_an_list=phuong_an_list,
        muc_tin_cay=muc_tin_cay,
    )
 
    in_tom_tat(
        ket_qua_rows,
        chi_tiet_rows,
        do_phuc_tap_rows,
        phuong_an_list,
        time.perf_counter() - t_bat_dau,
        out_dir,
    )
 
 
if __name__ == "__main__":
    main()
 
