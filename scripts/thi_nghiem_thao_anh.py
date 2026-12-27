"""Cụm thí nghiệm phân tích và vẽ biểu đồ phần của Nguyễn Thảo Anh (24110001).

Đề tài B1 — Nhóm 05 (Số điều kiện quyết định điều gì).
Phạm vi checklist:
- C13: Quét ngưỡng dừng `tol` để tách sai số dừng/tối ưu khỏi sàn làm tròn (kèm Ridge X^T X vs SVD).
- C15: Tổng hợp hồi quy độ dốc log-log số vòng lặp theo `kappa` trên 3 họ bài toán (có lọc `max_iter`).
- C16: Thí nghiệm nghịch 1 — CG mất tính trực giao, vượt ngưỡng lý thuyết `n` bước khi `kappa >= 1e6`.
- C17: Thí nghiệm nghịch 2 — CG dừng sớm ảo (`||r_k||/||r_0|| <= tol` nhưng sai số nghiệm thật rất lớn).
- C18: Vẽ `hinh_tach_sai_so.png` và phần CG trong `hinh_thi_nghiem_nghich.png`.
- C19: Vẽ `hinh_vong_lap_theo_kappa.png` (dùng chung được cho cả 2 phương án lẫn 4 phương án khi ghép).

Cách chạy độc lập tại thư mục gốc đồ án (đặt tệp tại `scripts/thi_nghiem_thao_anh.py`):
    python -m scripts.thi_nghiem_thao_anh --config config.yaml
(hoặc bỏ `--config` nếu chưa có/muốn dùng cấu hình mặc định).

Tệp cũng xuất sẵn các hàm để `scripts/run_all.py` của Thu Hiền import và gọi trực tiếp.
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
import sys
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

try:
    import yaml
except ImportError:
    yaml = None

from src.bai_toan import (
    BaiToan,
    tao_bac_hai_gom_cum,
    tao_bac_hai_trai_deu,
    tao_ridge_lech_thang,
)
from src.do_dac import hoi_quy_log_log_co_loc, tach_nguon_sai_so
from src.thuat_toan import chay_thuat_toan

PHUONG_AN_THAO_ANH = ["gd_co_dinh", "cg"]
PHUONG_AN_CHUAN_NHOM = ["gd_co_dinh", "nesterov", "cg", "lbfgs"]

BAC_LY_THUYET_KAPPA = {
    "gd_co_dinh": 1.0,
    "nesterov": 0.5,
    "cg": 0.5,  # cận xấu nhất khi phổ trải đều
    "lbfgs": float("nan"),
}

MAU_PHUONG_AN = {
    "gd_co_dinh": "#d62728",
    "nesterov": "#1f77b4",
    "cg": "#2ca02c",
    "lbfgs": "#9467bd",
}

NHAN_HIEN_THI = {
    "gd_co_dinh": "GD bước cố định",
    "nesterov": "Nesterov",
    "cg": "CG",
    "lbfgs": "L-BFGS",
}

COT_TACH_SAI_SO = [
    "loai_tn",
    "nhan_tham_so",
    "phuong_an",
    "bai_toan",
    "kich_co",
    "seed",
    "kappa",
    "tol",
    "so_vong_lap",
    "hoi_tu",
    "chuan_grad_cuoi",
    "sai_so_tong",
    "sai_so_toi_uu",
    "sai_so_lam_tron",
    "phan_du_tuong_doi",
    "can_tren_dieu_kien",
    "san_lam_tron_ly_thuyet",
]

COT_DO_PHUC_TAP = [
    "dai_luong",
    "bai_toan",
    "phuong_an",
    "bac_ly_thuyet",
    "do_doc",
    "he_so_chan",
    "r2",
    "sai_so_chuan_doc",
    "so_diem",
    "ty_le_hoi_tu",
    "so_diem_bi_loc",
]

COT_TN_NGHICH = [
    "nhom_tn",
    "nhan_tham_so",
    "phuong_an",
    "bai_toan",
    "kich_co",
    "seed",
    "kappa",
    "tol",
    "so_vong_lap",
    "hoi_tu",
    "vuot_nguong_n",
    "sai_so_tong",
    "sai_so_toi_uu",
    "sai_so_lam_tron",
    "phan_du_tuong_doi",
    "can_tren_dieu_kien",
    "san_lam_tron_ly_thuyet",
    "chuan_grad_cuoi",
    "thoi_gian_s",
    "bo_nho_byte",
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
    "so_vong_lap",
    "hoi_tu",
    "chuan_grad_cuoi",
    "sai_so_tong",
    "thoi_gian_s",
    "thoi_gian_moi_vong_s",
    "bo_nho_byte",
    "bo_nho_bai_toan_byte",
]


CAU_HINH_MAC_DINH: dict[str, Any] = {
    "chay_chung": {
        "tol": 1.0e-6,
        "max_iter_quet_kappa": 60000,
        "seeds": [0, 1, 2, 3, 4],
        "ket_qua_dir": "results",
        "muc_tin_cay": 0.95,
    },
    "phan_cong": {
        "gd_co_dinh": "NguyenThaoAnh",
        "cg": "NguyenThaoAnh",
    },
    "tham_so_thuat_toan": {
        "gd_che_do_buoc": "1_tren_L",
    },
    "thi_nghiem_chinh": {
        "n_mac_dinh": 80,
        "kappa_list": [10, 50, 200, 1000, 3000],
        "gom_cum": {
            "so_tri_rieng_lon": 5,
            "do_nhieu_cum": 0.05,
        },
        "ridge": {
            "m_ratio": 2.0,
            "lam": 1.0,
            "tuong_quan_rho": 0.9,
            "do_lech_thang_list": [1.0, 5.0, 15.0, 40.0],
            "nhieu_std": 0.1,
        },
    },
    "thi_nghiem_nghich": {
        "kich_thuoc_n": 80,
        "kappa_cg_on_dinh": [1.0e2, 1.0e4, 1.0e6, 1.0e8],
        "max_iter_cg_on_dinh": 2000,
        "tol_cg_on_dinh": 1.0e-6,
    },
    "thi_nghiem_thao_anh": {
        "tol_list": [1.0e-2, 1.0e-4, 1.0e-6, 1.0e-8],
        "kappa_quet_tol": [1.0e2, 1.0e4, 1.0e6],
        "max_iter_quet_tol": 60000,
        "ridge_lech_thang_sai_so": [1.0e1, 1.0e3, 1.0e5, 1.0e7, 1.0e8],
        "ridge_lam_sai_so": 1.0e-12,
        "n_ridge_sai_so": 40,
    },
}


# ============================================================
# Tiện ích nội bộ (cấu hình, CSV, đo lường, khoảng tin cậy)
# ============================================================


def _tron_cau_hinh(mac_dinh: dict[str, Any], ghi_de: dict[str, Any]) -> dict[str, Any]:
    kq: dict[str, Any] = {}
    for k, v in mac_dinh.items():
        if isinstance(v, dict):
            kq[k] = _tron_cau_hinh(v, ghi_de.get(k, {}) if isinstance(ghi_de.get(k), dict) else {})
        else:
            kq[k] = ghi_de[k] if k in ghi_de else v
    for k, v in ghi_de.items():
        if k not in kq:
            kq[k] = v
    return kq


def doc_cau_hinh(duong_dan: str | Path | None) -> dict[str, Any]:
    """Đọc config.yaml (nếu có) và bổ sung giá trị mặc định cho khóa còn thiếu."""
    if duong_dan is None:
        return _tron_cau_hinh(CAU_HINH_MAC_DINH, {})
    p = Path(duong_dan)
    if not p.is_absolute():
        p_root = ROOT_DIR / p
        if p_root.exists():
            p = p_root
    if not p.exists():
        print(f"[CẢNH BÁO] Không tìm thấy {p}; dùng cấu hình mặc định.")
        return _tron_cau_hinh(CAU_HINH_MAC_DINH, {})
    if yaml is None:
        raise ImportError("Cần cài PyYAML để đọc tệp config.yaml.")
    with p.open("r", encoding="utf-8") as f:
        du_lieu = yaml.safe_load(f) or {}
    return _tron_cau_hinh(CAU_HINH_MAC_DINH, du_lieu)


def ghi_csv(duong_dan: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    with duong_dan.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _do_thoi_gian_va_bo_nho(ham_chay) -> tuple[Any, float, int]:
    """Tách lượt bấm giờ (perf_counter) khỏi lượt đo bộ nhớ (tracemalloc)."""
    t0 = time.perf_counter()
    kq = ham_chay()
    thoi_gian_s = time.perf_counter() - t0

    tracemalloc.start()
    _ = ham_chay()
    _, peak_byte = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return kq, float(thoi_gian_s), int(peak_byte)


def _khoang_tin_cay_t(gia_tri: list[float], muc_tin_cay: float = 0.95) -> tuple[float, float, float]:
    """Trả về (trung_binh, ci_thap, ci_cao) theo phân phối Student-t."""
    arr = np.asarray(gia_tri, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    tb = float(np.mean(arr))
    if n == 1:
        return tb, tb, tb
    sd = float(np.std(arr, ddof=1))
    if sd == 0.0:
        return tb, tb, tb
    t_crit = float(stats.t.ppf(0.5 + muc_tin_cay / 2.0, df=n - 1))
    bien = t_crit * sd / np.sqrt(n)
    return tb, tb - bien, tb + bien


def _tinh_yerr_log(means: np.ndarray, lows: np.ndarray, highs: np.ndarray) -> np.ndarray:
    """Tính biên sai số an toàn trên trục log để cận dưới luôn dương."""
    lo_an_toan = np.maximum(lows, means * 0.2)
    err_lo = np.maximum(means - lo_an_toan, 0.0)
    err_hi = np.maximum(highs - means, 0.0)
    return np.vstack([err_lo, err_hi])


# ============================================================
# [C13] Thí nghiệm tách nguồn sai số: quét `tol` & Ridge X^T X vs SVD
# ============================================================


def chay_quet_tol(
    cfg: dict[str, Any],
    phuong_an_list: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Quét ngưỡng dừng `tol` trên Bậc hai để tách sai số tối ưu khỏi sàn làm tròn."""
    pa_list = phuong_an_list or PHUONG_AN_THAO_ANH
    seeds = [int(s) for s in cfg["chay_chung"]["seeds"]]
    cfg_tt = cfg["tham_so_thuat_toan"]
    n = int(cfg["thi_nghiem_chinh"]["n_mac_dinh"])
    cfg_ta = cfg["thi_nghiem_thao_anh"]
    tol_list = [float(t) for t in cfg_ta["tol_list"]]
    kappa_list = [float(k) for k in cfg_ta["kappa_quet_tol"]]
    max_iter = int(cfg_ta["max_iter_quet_tol"])

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for kf in kappa_list:
            bt = tao_bac_hai_trai_deu(n=n, kappa=kf, seed=seed, xoay_truc=True)
            for tol in tol_list:
                for pa in pa_list:
                    kq = chay_thuat_toan(
                        pa, bt, tol=tol, max_iter=max_iter, params=cfg_tt
                    )
                    nguon = tach_nguon_sai_so(bt, kq)
                    rows.append(
                        {
                            "loai_tn": "quet_tol",
                            "nhan_tham_so": f"kappa={kf:g};tol={tol:.0e}",
                            "phuong_an": pa,
                            "bai_toan": bt.ten,
                            "kich_co": bt.kich_co,
                            "seed": seed,
                            "kappa": bt.kappa,
                            "tol": tol,
                            "so_vong_lap": kq.so_vong_lap,
                            "hoi_tu": int(kq.hoi_tu),
                            "chuan_grad_cuoi": kq.grad_norm_cuoi,
                            **nguon,
                        }
                    )
    return rows


def chay_ridge_normal_vs_svd(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """So sánh nghiệm phương trình chuẩn (X^T X) với đối chứng SVD khi độ lệch thang tăng."""
    seeds = [int(s) for s in cfg["chay_chung"]["seeds"]]
    cfg_ridge = cfg["thi_nghiem_chinh"]["ridge"]
    cfg_ta = cfg["thi_nghiem_thao_anh"]
    n = int(cfg_ta["n_ridge_sai_so"])
    lam = float(cfg_ta["ridge_lam_sai_so"])
    scales = [float(s) for s in cfg_ta["ridge_lech_thang_sai_so"]]
    eps_may = float(np.finfo(np.float64).eps)

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for sf in scales:
            bt = tao_ridge_lech_thang(
                n=n,
                seed=seed,
                m_ratio=float(cfg_ridge["m_ratio"]),
                lam=lam,
                rho=float(cfg_ridge["tuong_quan_rho"]),
                do_lech_thang=sf,
                nhieu_std=float(cfg_ridge["nhieu_std"]),
            )
            norm_ref = float(np.linalg.norm(bt.x_star))
            mau_ref = norm_ref if norm_ref > 0.0 else 1.0
            if bt.x_solve is not None and np.all(np.isfinite(bt.x_solve)):
                lech_normal_svd = float(np.linalg.norm(bt.x_solve - bt.x_star)) / mau_ref
            else:
                lech_normal_svd = float("nan")

            rows.append(
                {
                    "loai_tn": "ridge_normal_vs_svd",
                    "nhan_tham_so": f"lech_thang={sf:.0e}",
                    "phuong_an": "normal_vs_svd",
                    "bai_toan": bt.ten,
                    "kich_co": bt.kich_co,
                    "seed": seed,
                    "kappa": bt.kappa,
                    "tol": float("nan"),
                    "so_vong_lap": 0,
                    "hoi_tu": int(np.isfinite(lech_normal_svd)),
                    "chuan_grad_cuoi": float("nan"),
                    "sai_so_tong": lech_normal_svd,
                    "sai_so_toi_uu": float("nan"),
                    "sai_so_lam_tron": lech_normal_svd,
                    "phan_du_tuong_doi": float("nan"),
                    "can_tren_dieu_kien": float("nan"),
                    "san_lam_tron_ly_thuyet": bt.kappa * eps_may,
                }
            )
    return rows


# ============================================================
# [C15] Quét kappa (khi chạy độc lập) & hồi quy độ dốc vòng lặp theo kappa
# ============================================================


def chay_quet_kappa_thao_anh(
    cfg: dict[str, Any],
    phuong_an_list: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Chạy quét kappa cho GD & CG trên 3 họ bài toán (Bậc hai trải đều, gom cụm, Ridge)."""
    pa_list = phuong_an_list or PHUONG_AN_THAO_ANH
    seeds = [int(s) for s in cfg["chay_chung"]["seeds"]]
    tol = float(cfg["chay_chung"]["tol"])
    max_iter = int(cfg["chay_chung"]["max_iter_quet_kappa"])
    cfg_tt = cfg["tham_so_thuat_toan"]
    cfg_chinh = cfg["thi_nghiem_chinh"]
    cfg_cum = cfg_chinh["gom_cum"]
    cfg_ridge = cfg_chinh["ridge"]
    n = int(cfg_chinh["n_mac_dinh"])

    chi_tiet_rows: list[dict[str, Any]] = []
    tach_ss_rows: list[dict[str, Any]] = []

    def ghi_mot_luot(nhan_ts: str, pa: str, bt: BaiToan, seed: int) -> None:
        nguoi_pt = str(cfg["phan_cong"].get(pa, "NguyenThaoAnh"))
        kq, t_s, mem_b = _do_thoi_gian_va_bo_nho(
            lambda: chay_thuat_toan(pa, bt, tol=tol, max_iter=max_iter, params=cfg_tt)
        )
        nguon = tach_nguon_sai_so(bt, kq)
        t_moi_vong = t_s / kq.so_vong_lap if kq.so_vong_lap > 0 else float("nan")
        chi_tiet_rows.append(
            {
                "loai_tn": "quet_kappa",
                "nhan_tham_so": nhan_ts,
                "phuong_an": pa,
                "nguoi_phu_trach": nguoi_pt,
                "bai_toan": bt.ten,
                "kich_co": bt.kich_co,
                "seed": seed,
                "kappa": bt.kappa,
                "so_vong_lap": kq.so_vong_lap,
                "hoi_tu": int(kq.hoi_tu),
                "chuan_grad_cuoi": kq.grad_norm_cuoi,
                "sai_so_tong": nguon["sai_so_tong"],
                "thoi_gian_s": t_s,
                "thoi_gian_moi_vong_s": t_moi_vong,
                "bo_nho_byte": mem_b,
                "bo_nho_bai_toan_byte": bt.bo_nho_bai_toan_byte,
            }
        )
        tach_ss_rows.append(
            {
                "loai_tn": "quet_kappa",
                "nhan_tham_so": nhan_ts,
                "phuong_an": pa,
                "bai_toan": bt.ten,
                "kich_co": bt.kich_co,
                "seed": seed,
                "kappa": bt.kappa,
                "tol": tol,
                "so_vong_lap": kq.so_vong_lap,
                "hoi_tu": int(kq.hoi_tu),
                "chuan_grad_cuoi": kq.grad_norm_cuoi,
                **nguon,
            }
        )

    for seed in seeds:
        for kappa in cfg_chinh["kappa_list"]:
            kf = float(kappa)
            nhan_k = f"kappa={kf:g}"
            bt_deu = tao_bac_hai_trai_deu(n, kf, seed, xoay_truc=True)
            bt_cum = tao_bac_hai_gom_cum(
                n,
                kf,
                seed,
                so_tri_rieng_lon=int(cfg_cum["so_tri_rieng_lon"]),
                do_nhieu_cum=float(cfg_cum["do_nhieu_cum"]),
            )
            for bt in (bt_deu, bt_cum):
                for pa in pa_list:
                    ghi_mot_luot(nhan_k, pa, bt, seed)

        for scale in cfg_ridge["do_lech_thang_list"]:
            sf = float(scale)
            bt_ridge = tao_ridge_lech_thang(
                n=n,
                seed=seed,
                m_ratio=float(cfg_ridge["m_ratio"]),
                lam=float(cfg_ridge["lam"]),
                rho=float(cfg_ridge["tuong_quan_rho"]),
                do_lech_thang=sf,
                nhieu_std=float(cfg_ridge["nhieu_std"]),
            )
            for pa in pa_list:
                ghi_mot_luot(f"lech_thang={sf:g}", pa, bt_ridge, seed)

    return chi_tiet_rows, tach_ss_rows


def tong_hop_vong_lap_theo_kappa(
    chi_tiet_rows: list[dict[str, Any]],
    phuong_an_list: list[str] | None = None,
) -> list[dict[str, Any]]:
    """[C15] Hồi quy log-log số vòng lặp theo kappa (lọc bỏ điểm chạm trần max_iter)."""
    pa_co_mat = sorted({str(r["phuong_an"]) for r in chi_tiet_rows if r["loai_tn"] == "quet_kappa"})
    pa_list = phuong_an_list or [pa for pa in PHUONG_AN_CHUAN_NHOM if pa in pa_co_mat] or pa_co_mat
    bai_toan_list = ("bac_hai_trai_deu", "bac_hai_gom_cum", "ridge_lech_thang")

    rows: list[dict[str, Any]] = []
    for ten_bt in bai_toan_list:
        for pa in pa_list:
            tap_loc = [
                r
                for r in chi_tiet_rows
                if r["loai_tn"] == "quet_kappa"
                and r["bai_toan"] == ten_bt
                and r["phuong_an"] == pa
            ]
            if not tap_loc:
                continue

            if ten_bt == "ridge_lech_thang":
                # Ridge có kappa đo thực biến thiên theo seed -> hồi quy trực tiếp trên mọi cặp (kappa, iter)
                xs = [float(r["kappa"]) for r in tap_loc]
                ys = [float(r["so_vong_lap"]) for r in tap_loc]
                hts = [bool(int(r["hoi_tu"]) == 1 and int(r["so_vong_lap"]) > 0) for r in tap_loc]
                bac_lt = float("nan")
                reg = hoi_quy_log_log_co_loc(xs, ys, hts)
            else:
                # Bậc hai có kappa cố định theo nhan_tham_so -> lấy TB theo nhóm hội tụ rồi hồi quy
                nhom: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for r in tap_loc:
                    nhom[str(r["nhan_tham_so"])].append(r)

                tong_diem = len(tap_loc)
                so_ht_tat_ca = sum(1 for r in tap_loc if int(r["hoi_tu"]) == 1 and int(r["so_vong_lap"]) > 0)
                xs_nhom: list[float] = []
                ys_nhom: list[float] = []
                ht_nhom: list[bool] = []
                for ds in sorted(nhom.values(), key=lambda g: float(np.mean([float(x["kappa"]) for x in g]))):
                    ds_ht = [x for x in ds if int(x["hoi_tu"]) == 1 and int(x["so_vong_lap"]) > 0]
                    k_tb = float(np.mean([float(x["kappa"]) for x in ds]))
                    if ds_ht:
                        xs_nhom.append(k_tb)
                        ys_nhom.append(float(np.mean([float(x["so_vong_lap"]) for x in ds_ht])))
                        ht_nhom.append(True)
                    else:
                        xs_nhom.append(k_tb)
                        ys_nhom.append(float(np.mean([float(x["so_vong_lap"]) for x in ds])))
                        ht_nhom.append(False)

                reg = hoi_quy_log_log_co_loc(xs_nhom, ys_nhom, ht_nhom)
                reg["ty_le_hoi_tu"] = so_ht_tat_ca / tong_diem if tong_diem > 0 else float("nan")
                reg["so_diem_bi_loc"] = tong_diem - so_ht_tat_ca
                bac_lt = BAC_LY_THUYET_KAPPA.get(pa, float("nan")) if ten_bt == "bac_hai_trai_deu" else float("nan")

            rows.append(
                {
                    "dai_luong": "vong_lap_theo_kappa",
                    "bai_toan": ten_bt,
                    "phuong_an": pa,
                    "bac_ly_thuyet": bac_lt,
                    **reg,
                }
            )
    return rows


# ============================================================
# [C16, C17] Thí nghiệm nghịch của CG (mất trực giao & dừng sớm ảo)
# ============================================================


def chay_tn_nghich_cg(
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Quét kappa từ 1e2 -> 1e8 trên bài bậc hai trải đều để tái lập 2 nghịch lý của CG."""
    seeds = [int(s) for s in cfg["chay_chung"]["seeds"]]
    cfg_nghich = cfg["thi_nghiem_nghich"]
    n_nghich = int(cfg_nghich["kich_thuoc_n"])
    kappa_list = [float(k) for k in cfg_nghich["kappa_cg_on_dinh"]]
    max_iter = int(cfg_nghich["max_iter_cg_on_dinh"])
    tol = float(cfg_nghich.get("tol_cg_on_dinh", cfg["chay_chung"]["tol"]))

    tn_nghich_rows: list[dict[str, Any]] = []
    tach_ss_rows: list[dict[str, Any]] = []

    for seed in seeds:
        for kf in kappa_list:
            bt = tao_bac_hai_trai_deu(n=n_nghich, kappa=kf, seed=seed, xoay_truc=True)
            kq, t_s, mem_b = _do_thoi_gian_va_bo_nho(
                lambda: chay_thuat_toan("cg", bt, tol=tol, max_iter=max_iter)
            )
            nguon = tach_nguon_sai_so(bt, kq)
            nhan_k = f"kappa={kf:g}"

            tn_nghich_rows.append(
                {
                    "nhom_tn": "cg_mat_truc_giao",
                    "nhan_tham_so": nhan_k,
                    "phuong_an": "cg",
                    "bai_toan": bt.ten,
                    "kich_co": bt.kich_co,
                    "seed": seed,
                    "kappa": bt.kappa,
                    "tol": tol,
                    "so_vong_lap": kq.so_vong_lap,
                    "hoi_tu": int(kq.hoi_tu),
                    "vuot_nguong_n": int(kq.so_vong_lap > n_nghich),
                    "sai_so_tong": nguon["sai_so_tong"],
                    "sai_so_toi_uu": nguon["sai_so_toi_uu"],
                    "sai_so_lam_tron": nguon["sai_so_lam_tron"],
                    "phan_du_tuong_doi": nguon["phan_du_tuong_doi"],
                    "can_tren_dieu_kien": nguon["can_tren_dieu_kien"],
                    "san_lam_tron_ly_thuyet": nguon["san_lam_tron_ly_thuyet"],
                    "chuan_grad_cuoi": kq.grad_norm_cuoi,
                    "thoi_gian_s": t_s,
                    "bo_nho_byte": mem_b,
                }
            )
            tach_ss_rows.append(
                {
                    "loai_tn": "cg_mat_truc_giao",
                    "nhan_tham_so": nhan_k,
                    "phuong_an": "cg",
                    "bai_toan": bt.ten,
                    "kich_co": bt.kich_co,
                    "seed": seed,
                    "kappa": bt.kappa,
                    "tol": tol,
                    "so_vong_lap": kq.so_vong_lap,
                    "hoi_tu": int(kq.hoi_tu),
                    "chuan_grad_cuoi": kq.grad_norm_cuoi,
                    **nguon,
                }
            )

    return tn_nghich_rows, tach_ss_rows


# ============================================================
# [C18] Biểu đồ tách nguồn sai số & biểu đồ TN nghịch của CG
# ============================================================


def ve_hinh_tach_sai_so(
    tach_ss_rows: list[dict[str, Any]],
    duong_dan: Path,
) -> None:
    """Xuất hinh_tach_sai_so.png gồm 3 panel: Bậc hai (CG), Ridge (X^T X vs SVD) và quét tol."""
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8))

    # Panel 1: Bậc hai trải đều (CG) theo kappa
    ax = axes[0]
    nhom_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in tach_ss_rows:
        if r["loai_tn"] in ("quet_kappa", "cg_mat_truc_giao") and r["bai_toan"] == "bac_hai_trai_deu" and r["phuong_an"] == "cg":
            nhom_q[str(r["nhan_tham_so"])].append(r)
    if nhom_q:
        diem = []
        for ds in nhom_q.values():
            k_tb = float(np.mean([float(x["kappa"]) for x in ds]))
            ss_tong = [float(x["sai_so_tong"]) for x in ds if np.isfinite(x["sai_so_tong"]) and float(x["sai_so_tong"]) > 0.0]
            ss_tu = [float(x["sai_so_toi_uu"]) for x in ds if np.isfinite(x["sai_so_toi_uu"]) and float(x["sai_so_toi_uu"]) > 0.0]
            ss_lt = [float(x["sai_so_lam_tron"]) for x in ds if np.isfinite(x["sai_so_lam_tron"]) and float(x["sai_so_lam_tron"]) > 0.0]
            san = [float(x["san_lam_tron_ly_thuyet"]) for x in ds if np.isfinite(x["san_lam_tron_ly_thuyet"]) and float(x["san_lam_tron_ly_thuyet"]) > 0.0]
            diem.append(
                (
                    k_tb,
                    float(np.mean(ss_tong)) if ss_tong else float("nan"),
                    float(np.mean(ss_tu)) if ss_tu else float("nan"),
                    float(np.mean(ss_lt)) if ss_lt else float("nan"),
                    float(np.mean(san)) if san else float("nan"),
                )
            )
        diem.sort(key=lambda item: item[0])
        ks = [d[0] for d in diem]
        ax.loglog(ks, [d[1] for d in diem], "o-", color="#1f77b4", label=r"Tổng $\|x - x^\star\|/\|x^\star\|$")
        ax.loglog(ks, [d[2] for d in diem], "s--", color="#ff7f0e", label=r"Tối ưu $\|x - x_{\mathrm{solve}}\|/\|x^\star\|$")
        ax.loglog(ks, [d[3] for d in diem], "^--", color="#2ca02c", label=r"Làm tròn $\|x_{\mathrm{solve}} - x^\star\|/\|x^\star\|$")
        ax.loglog(ks, [d[4] for d in diem], ":", color="black", label=r"Sàn $\kappa \cdot \varepsilon_{\mathrm{máy}}$")
    ax.set_title("Bậc hai trải đều (CG, tol = 1e-6)")
    ax.set_xlabel(r"Số điều kiện $\kappa$")
    ax.set_ylabel("Sai số tương đối")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8)

    # Panel 2: Ridge — phương trình chuẩn (X^T X) vs đối chứng SVD
    ax = axes[1]
    nhom_r: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in tach_ss_rows:
        if r["loai_tn"] in ("quet_kappa", "ridge_normal_vs_svd") and r["bai_toan"] == "ridge_lech_thang":
            if r["phuong_an"] in ("cg", "normal_vs_svd"):
                key = f"{r['loai_tn']}|{r['phuong_an']}|{r['nhan_tham_so']}"
                nhom_r[key].append(r)
    series_r: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for key, ds in nhom_r.items():
        loai_tn, pa, _ = key.split("|", 2)
        k_tb = float(np.mean([float(x["kappa"]) for x in ds]))
        lt_vals = [float(x["sai_so_lam_tron"]) for x in ds if np.isfinite(x["sai_so_lam_tron"]) and float(x["sai_so_lam_tron"]) > 0.0]
        san_vals = [float(x["san_lam_tron_ly_thuyet"]) for x in ds if np.isfinite(x["san_lam_tron_ly_thuyet"]) and float(x["san_lam_tron_ly_thuyet"]) > 0.0]
        if lt_vals:
            series_r[f"{loai_tn}|{pa}"].append(
                (k_tb, float(np.mean(lt_vals)), float(np.mean(san_vals)) if san_vals else float("nan"))
            )
    k_all: list[float] = []
    san_all: list[float] = []
    for k_series, pts in series_r.items():
        pts.sort(key=lambda item: item[0])
        ks_p = [p[0] for p in pts]
        ys_p = [p[1] for p in pts]
        k_all.extend(ks_p)
        san_all.extend([p[2] for p in pts])
        if k_series.endswith("normal_vs_svd"):
            ax.loglog(ks_p, ys_p, "D-", color="#d62728", label=r"$\|w_{\mathrm{normal}} - w_{\mathrm{SVD}}\|/\|w_{\mathrm{SVD}}\|$ (cực lệch)")
        else:
            ax.loglog(ks_p, ys_p, "^-", color="#2ca02c", label=r"$\|w_{\mathrm{normal}} - w_{\mathrm{SVD}}\|/\|w_{\mathrm{SVD}}\|$ (dải chính)")
            # Vẽ thêm tổng sai số lặp CG để đối chứng tách rời với sai số lập bài toán
            pts_cg_tong = []
            for key, ds in nhom_r.items():
                if key.startswith("quet_kappa|cg|"):
                    k_tb = float(np.mean([float(x["kappa"]) for x in ds]))
                    t_vals = [float(x["sai_so_tong"]) for x in ds if np.isfinite(x["sai_so_tong"]) and float(x["sai_so_tong"]) > 0.0]
                    if t_vals:
                        pts_cg_tong.append((k_tb, float(np.mean(t_vals))))
            if pts_cg_tong:
                pts_cg_tong.sort(key=lambda item: item[0])
                ax.loglog([p[0] for p in pts_cg_tong], [p[1] for p in pts_cg_tong], "o--", color="#1f77b4", label=r"Sai số lặp CG $\|w - w_{\mathrm{SVD}}\|/\|w_{\mathrm{SVD}}\|$")
    if k_all:
        order = np.argsort(k_all)
        ax.loglog(np.array(k_all)[order], np.array(san_all)[order], ":", color="black", label=r"Sàn $\kappa \cdot \varepsilon_{\mathrm{máy}}$")
    ax.set_title(r"Ridge: phương trình chuẩn ($X^\top X$) vs SVD")
    ax.set_xlabel(r"Số điều kiện $\kappa(H_f)$ (TB theo nhóm)")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.6)

    # Panel 3: Quét tol (C13) — sai số dừng giảm theo tol cho tới khi chạm sàn làm tròn
    ax = axes[2]
    nhom_tol: dict[tuple[str, float, float], list[dict[str, Any]]] = defaultdict(list)
    for r in tach_ss_rows:
        if r["loai_tn"] == "quet_tol" and np.isfinite(r["tol"]):
            # Làm tròn log10(kappa) để gom theo mức kappa mục tiêu qua các seed
            k_muc = round(float(r["kappa"]), 0)
            nhom_tol[(str(r["phuong_an"]), k_muc, float(r["tol"]))].append(r)
    k_muc_list = sorted({k_muc for _, k_muc, _ in nhom_tol.keys()})
    mau_k = ["#2ca02c", "#1f77b4", "#d62728", "#9467bd"]
    kieu_pa = {"cg": "-", "gd_co_dinh": "--"}
    marker_pa = {"cg": "o", "gd_co_dinh": "s"}
    for idx_k, k_muc in enumerate(k_muc_list):
        c_k = mau_k[idx_k % len(mau_k)]
        for pa in ("cg", "gd_co_dinh"):
            pts = []
            for (p_name, km, tol_v), ds in nhom_tol.items():
                if p_name == pa and km == k_muc:
                    vals = [float(x["sai_so_tong"]) for x in ds if np.isfinite(x["sai_so_tong"]) and float(x["sai_so_tong"]) > 0.0]
                    ht_tb = float(np.mean([int(x["hoi_tu"]) for x in ds]))
                    if vals:
                        pts.append((tol_v, float(np.mean(vals)), ht_tb))
            if not pts:
                continue
            pts.sort(key=lambda item: item[0])
            ts = np.array([p[0] for p in pts])
            ys = np.array([p[1] for p in pts])
            hts = np.array([p[2] for p in pts])
            ax.loglog(ts, ys, linestyle=kieu_pa[pa], color=c_k, linewidth=1.4, label=rf"{NHAN_HIEN_THI[pa]}, $\kappa=10^{{{int(round(np.log10(k_muc)))}}}$")
            mask_du = hts >= 1.0 - 1e-12
            if np.any(mask_du):
                ax.loglog(ts[mask_du], ys[mask_du], linestyle="none", marker=marker_pa[pa], color=c_k, markersize=5.5)
            if np.any(~mask_du):
                ax.loglog(
                    ts[~mask_du],
                    ys[~mask_du],
                    linestyle="none",
                    marker=marker_pa[pa],
                    markerfacecolor="white",
                    markeredgecolor=c_k,
                    markeredgewidth=1.5,
                    markersize=6.0,
                )
    ax.set_title("Quét ngưỡng dừng tol (rỗng: chạm trần max_iter)")
    ax.set_xlabel("Dung sai tương đối tol")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.3, loc="best")

    fig.tight_layout()
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(duong_dan, dpi=160)
    plt.close(fig)


def ve_hinh_thi_nghiem_nghich_cg(
    tn_nghich_rows: list[dict[str, Any]],
    duong_dan: Path,
    muc_tin_cay: float = 0.95,
) -> None:
    """Xuất hinh_thi_nghiem_nghich.png (phần CG: C16 vượt n bước & C17 dừng sớm ảo)."""
    tap_cg = [r for r in tn_nghich_rows if r["nhom_tn"] == "cg_mat_truc_giao" and r["so_vong_lap"] > 0]
    if not tap_cg:
        return

    nhom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in tap_cg:
        nhom[str(r["nhan_tham_so"])].append(r)

    diem = []
    for ds in nhom.values():
        k_tb = float(np.mean([float(x["kappa"]) for x in ds]))
        it_tb, it_lo, it_hi = _khoang_tin_cay_t([float(x["so_vong_lap"]) for x in ds], muc_tin_cay)
        err_tb, err_lo, err_hi = _khoang_tin_cay_t([float(x["sai_so_tong"]) for x in ds], muc_tin_cay)
        res_r0 = [float(x["chuan_grad_cuoi"]) for x in ds if np.isfinite(x["chuan_grad_cuoi"]) and float(x["chuan_grad_cuoi"]) > 0.0]
        res_b = [float(x["phan_du_tuong_doi"]) for x in ds if np.isfinite(x["phan_du_tuong_doi"]) and float(x["phan_du_tuong_doi"]) > 0.0]
        san_tb = float(np.mean([float(x["san_lam_tron_ly_thuyet"]) for x in ds]))
        ty_le_ht = float(np.mean([int(x["hoi_tu"]) for x in ds]))
        diem.append(
            {
                "k": k_tb,
                "it_tb": it_tb,
                "it_lo": it_lo,
                "it_hi": it_hi,
                "err_tb": err_tb,
                "err_lo": err_lo,
                "err_hi": err_hi,
                "res_r0": float(np.mean(res_r0)) if res_r0 else float("nan"),
                "res_b": float(np.mean(res_b)) if res_b else float("nan"),
                "san": san_tb,
                "ht": ty_le_ht,
            }
        )
    diem.sort(key=lambda d: d["k"])

    ks = np.array([d["k"] for d in diem], dtype=np.float64)
    n_ref = int(tap_cg[0]["kich_co"])
    tol_ref = float(tap_cg[0]["tol"]) if "tol" in tap_cg[0] and np.isfinite(tap_cg[0]["tol"]) else 1.0e-6

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel A (C16): Số vòng lặp CG vượt n bước do mất trực giao
    ax = axes[0]
    it_m = np.array([d["it_tb"] for d in diem], dtype=np.float64)
    it_yerr = _tinh_yerr_log(it_m, np.array([d["it_lo"] for d in diem]), np.array([d["it_hi"] for d in diem]))
    ax.errorbar(ks, it_m, yerr=it_yerr, marker="o", color=MAU_PHUONG_AN["cg"], linewidth=1.7, capsize=3.5, label="Vòng lặp CG thực đo (KTC 95%)")
    ax.axhline(n_ref, color="black", linestyle="--", linewidth=1.3, label=f"Ngưỡng lý thuyết n = {n_ref}")
    for d in diem:
        ax.annotate(f"{d['it_tb']:.0f}", (d["k"], d["it_tb"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Số điều kiện $\kappa$")
    ax.set_ylabel("Số vòng lặp CG")
    ax.set_title("TN nghịch 1: CG vượt n bước do mất trực giao")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5)

    # Panel B (C17): Dừng sớm ảo — phần dư nhỏ nhưng sai số nghiệm thật rất lớn
    ax = axes[1]
    err_m = np.array([d["err_tb"] for d in diem], dtype=np.float64)
    err_yerr = _tinh_yerr_log(err_m, np.array([d["err_lo"] for d in diem]), np.array([d["err_hi"] for d in diem]))
    ax.errorbar(ks, err_m, yerr=err_yerr, marker="o", color="#d62728", linewidth=1.7, capsize=3.5, label=r"Sai số nghiệm $\|x_k - x^\star\|/\|x^\star\|$")
    ax.loglog(ks, [d["res_r0"] for d in diem], "s--", color=MAU_PHUONG_AN["cg"], label=r"Phần dư dừng $\|r_k\|/\|r_0\|$")
    ax.loglog(ks, [d["res_b"] for d in diem], "^:", color="#1f77b4", label=r"Phần dư chuẩn $\|r_k\|/\|b\|$")
    ax.axhline(tol_ref, color="#666666", linestyle="-.", linewidth=1.1, label=f"Ngưỡng tol = {tol_ref:.0e}")
    ax.loglog(ks, [d["san"] for d in diem], ":", color="black", label=r"Sàn $\kappa \cdot \varepsilon_{\mathrm{máy}}$")
    for d in diem:
        nhan = f"{d['err_tb']:.1e}"
        ax.annotate(nhan, (d["k"], d["err_tb"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Số điều kiện $\kappa$")
    ax.set_ylabel("Độ lớn tương đối")
    ax.set_title("TN nghịch 2: CG báo hội tụ nhưng nghiệm lệch lớn")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="best")

    fig.tight_layout()
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(duong_dan, dpi=160)
    plt.close(fig)


# ============================================================
# [C19] Biểu đồ số vòng lặp theo kappa trên 3 họ bài toán
# ============================================================


def ve_hinh_vong_lap_theo_kappa(
    chi_tiet_rows: list[dict[str, Any]],
    duong_dan: Path,
    do_phuc_tap_rows: list[dict[str, Any]] | None = None,
    muc_tin_cay: float = 0.95,
    phuong_an_list: list[str] | None = None,
) -> None:
    """Xuất hinh_vong_lap_theo_kappa.png kèm thanh sai số log an toàn và độ dốc hồi quy."""
    pa_co_mat = {str(r["phuong_an"]) for r in chi_tiet_rows if r["loai_tn"] == "quet_kappa"}
    pa_list = phuong_an_list or [pa for pa in PHUONG_AN_CHUAN_NHOM if pa in pa_co_mat] or sorted(pa_co_mat)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    cau_hinh_panel = [
        (axes[0], "bac_hai_trai_deu", "Bậc hai phổ trải đều"),
        (axes[1], "bac_hai_gom_cum", "Bậc hai phổ gom cụm"),
        (axes[2], "ridge_lech_thang", "Ridge lệch thang & tương quan"),
    ]
    gd_neo: tuple[float, float] | None = None
    cg_neo: tuple[float, float] | None = None

    for ax, ten_bt, tieu_de in cau_hinh_panel:
        for pa in pa_list:
            nhom: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in chi_tiet_rows:
                if (
                    r["loai_tn"] == "quet_kappa"
                    and r["bai_toan"] == ten_bt
                    and r["phuong_an"] == pa
                    and int(r["so_vong_lap"]) > 0
                ):
                    nhom[str(r["nhan_tham_so"])].append(r)
            if not nhom:
                continue

            diem = []
            for ds in nhom.values():
                k_tb = float(np.mean([float(x["kappa"]) for x in ds]))
                it_tb, it_lo, it_hi = _khoang_tin_cay_t([float(x["so_vong_lap"]) for x in ds], muc_tin_cay)
                ty_le_ht = float(np.mean([int(x["hoi_tu"]) for x in ds]))
                diem.append((k_tb, it_tb, it_lo, it_hi, ty_le_ht))
            diem.sort(key=lambda item: item[0])

            ks = np.array([d[0] for d in diem], dtype=np.float64)
            ms = np.array([d[1] for d in diem], dtype=np.float64)
            los = np.array([d[2] for d in diem], dtype=np.float64)
            his = np.array([d[3] for d in diem], dtype=np.float64)
            hts = np.array([d[4] for d in diem], dtype=np.float64)

            nhan_pa = NHAN_HIEN_THI.get(pa, pa)
            if do_phuc_tap_rows:
                d_row = next(
                    (
                        d
                        for d in do_phuc_tap_rows
                        if d["dai_luong"] == "vong_lap_theo_kappa"
                        and d["bai_toan"] == ten_bt
                        and d["phuong_an"] == pa
                    ),
                    None,
                )
                if d_row is not None and np.isfinite(d_row["do_doc"]):
                    nhan_pa = f"{nhan_pa} (dốc={d_row['do_doc']:.2f})"

            mau = MAU_PHUONG_AN.get(pa, "#333333")
            yerr = _tinh_yerr_log(ms, los, his)
            ax.errorbar(ks, ms, yerr=yerr, color=mau, linewidth=1.6, capsize=3, label=nhan_pa)

            # Chấm đặc nếu 100% seed hội tụ; chấm rỗng nếu có seed chạm trần max_iter
            mask_du = hts >= 1.0 - 1e-12
            if np.any(mask_du):
                ax.loglog(ks[mask_du], ms[mask_du], linestyle="none", marker="o", color=mau, markersize=6)
            if np.any(~mask_du):
                ax.loglog(
                    ks[~mask_du],
                    ms[~mask_du],
                    linestyle="none",
                    marker="o",
                    markerfacecolor="white",
                    markeredgecolor=mau,
                    markeredgewidth=1.6,
                    markersize=6.5,
                )

            if ten_bt == "bac_hai_trai_deu" and pa == "gd_co_dinh" and ks.size >= 1:
                gd_neo = (float(ks[0]), float(ms[0]))
            if ten_bt == "bac_hai_trai_deu" and pa == "cg" and ks.size >= 1:
                cg_neo = (float(ks[0]), float(ms[0]))

        if ten_bt == "bac_hai_trai_deu":
            k_min, k_max = ax.get_xlim()
            k_ref = np.geomspace(max(k_min, 1.0), k_max, 20)
            if gd_neo is not None:
                ax.loglog(k_ref, gd_neo[1] * (k_ref / gd_neo[0]) ** 1.0, ":", color="#777777", label=r"Tham chiếu $\propto \kappa$")
            if cg_neo is not None:
                ax.loglog(k_ref, cg_neo[1] * (k_ref / cg_neo[0]) ** 0.5, "--", color="#444444", label=r"Tham chiếu $\propto \kappa^{0.5}$")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(tieu_de)
        ax.set_xlabel(r"Số điều kiện $\kappa$ (TB theo nhóm)" if ten_bt == "ridge_lech_thang" else r"Số điều kiện $\kappa$")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.8, loc="best")

    axes[0].set_ylabel("Số vòng lặp TB (chấm rỗng: chạm trần max_iter)")
    fig.tight_layout()
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(duong_dan, dpi=160)
    plt.close(fig)


# ============================================================
# Chạy trọn cụm thí nghiệm & xuất tệp CSV + PNG
# ============================================================


def main() -> None:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="Chạy cụm thí nghiệm C13, C15–C19 của Nguyễn Thảo Anh.")
    parser.add_argument("--config", type=str, default=None, help="Đường dẫn tới config.yaml (tùy chọn).")
    args = parser.parse_args()

    cfg = doc_cau_hinh(args.config)
    out_dir_str = str(cfg["chay_chung"]["ket_qua_dir"])
    out_dir = Path(out_dir_str)
    if not out_dir.is_absolute():
        out_dir = ROOT_DIR / out_dir
    out_dir = out_dir / "rieng_thao_anh"  # không ghi đè số liệu chính thức
    out_dir.mkdir(parents=True, exist_ok=True)
    muc_tin_cay = float(cfg["chay_chung"].get("muc_tin_cay", 0.95))

    print("[1/4] Chạy quét kappa (C15) trên 3 họ bài toán cho GD & CG...")
    chi_tiet_rows, tach_ss_kappa = chay_quet_kappa_thao_anh(cfg)
    do_phuc_tap_rows = tong_hop_vong_lap_theo_kappa(chi_tiet_rows)

    print("[2/4] Chạy quét tol và Ridge X^T X vs SVD (C13)...")
    tach_ss_tol = chay_quet_tol(cfg)
    tach_ss_ridge_ext = chay_ridge_normal_vs_svd(cfg)

    print("[3/4] Chạy thí nghiệm nghịch CG (C16, C17)...")
    tn_nghich_rows, tach_ss_nghich = chay_tn_nghich_cg(cfg)

    tach_ss_all = tach_ss_kappa + tach_ss_tol + tach_ss_ridge_ext + tach_ss_nghich

    print("[4/4] Ghi CSV và xuất 3 biểu đồ PNG (C18, C19)...")
    ghi_csv(out_dir / "chi_tiet_thao_anh.csv", chi_tiet_rows, COT_CHI_TIET)
    ghi_csv(out_dir / "tach_sai_so.csv", tach_ss_all, COT_TACH_SAI_SO)
    ghi_csv(out_dir / "do_phuc_tap.csv", do_phuc_tap_rows, COT_DO_PHUC_TAP)
    ghi_csv(out_dir / "thi_nghiem_nghich.csv", tn_nghich_rows, COT_TN_NGHICH)

    ve_hinh_tach_sai_so(tach_ss_all, out_dir / "hinh_tach_sai_so.png")
    ve_hinh_thi_nghiem_nghich_cg(tn_nghich_rows, out_dir / "hinh_thi_nghiem_nghich.png", muc_tin_cay=muc_tin_cay)
    ve_hinh_vong_lap_theo_kappa(
        chi_tiet_rows,
        out_dir / "hinh_vong_lap_theo_kappa.png",
        do_phuc_tap_rows=do_phuc_tap_rows,
        muc_tin_cay=muc_tin_cay,
    )

    dt = time.perf_counter() - t0
    print(f"\nHoàn tất cụm C13, C15–C19 sau {dt:.2f}s -> {out_dir}")
    print("\n--- Tóm tắt độ dốc vòng lặp theo kappa (C15) ---")
    for r in do_phuc_tap_rows:
        doc = f"{r['do_doc']:.3f}" if np.isfinite(r["do_doc"]) else "N/A"
        r2 = f"{r['r2']:.3f}" if np.isfinite(r["r2"]) else "N/A"
        print(
            f"  {r['bai_toan']:18s} | {r['phuong_an']:10s} | dốc={doc:>6s} | "
            f"R^2={r2:>5s} | lọc={r['so_diem_bi_loc']:2d} | hội tụ={r['ty_le_hoi_tu']*100:5.1f}%"
        )

    print("\n--- Tóm tắt thí nghiệm nghịch CG (C16, C17) ---")
    nhom_cg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in tn_nghich_rows:
        nhom_cg[str(r["nhan_tham_so"])].append(r)
    for nhan, ds in sorted(nhom_cg.items(), key=lambda item: float(np.mean([float(x["kappa"]) for x in item[1]]))):
        it_tb = float(np.mean([float(x["so_vong_lap"]) for x in ds]))
        ht_tb = float(np.mean([int(x["hoi_tu"]) for x in ds])) * 100.0
        res_tb = float(np.mean([float(x["chuan_grad_cuoi"]) for x in ds]))
        err_tb = float(np.mean([float(x["sai_so_tong"]) for x in ds]))
        print(
            f"  {nhan:12s} | iter TB={it_tb:6.1f} | hội tụ={ht_tb:5.1f}% | "
            f"||r||/||r0||={res_tb:.2e} | sai số nghiệm={err_tb:.2e}"
        )


if __name__ == "__main__":
    main()
