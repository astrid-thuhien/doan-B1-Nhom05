from __future__ import annotations

import os

# Cố định 1 luồng BLAS trước khi import numpy/scipy để giữ thời gian đo ổn định và tái lập tốt
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import csv
import sys
import time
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
import yaml

from src.bai_toan import (
    BaiToan,
    tao_bac_hai_gom_cum,
    tao_bac_hai_trai_deu,
    tao_ridge_lech_thang,
)
from src.do_dac import (
    do_thoi_gian_va_bo_nho,
    hoi_quy_log_log,
    khoang_tin_cay_bootstrap,
    khoang_tin_cay_t,
    luu_thong_tin_moi_truong,
    tach_nguon_sai_so,
)
from src.thuat_toan import chay_thuat_toan

PHUONG_AN_LIST = ["gd_co_dinh", "nesterov", "cg", "adam"]

BAC_LY_THUYET_KAPPA = {
    "gd_co_dinh": 1.0,
    "nesterov": 0.5,
    "cg": 0.5,  # cận xấu nhất khi phổ trải đều
    "adam": float("nan"),
}

MAU_PHUONG_AN = {
    "gd_co_dinh": "#d62728",
    "nesterov": "#1f77b4",
    "cg": "#2ca02c",
    "adam": "#ff7f0e",
}

COT_KET_QUA_BAT_BUOC = [
    "phuong_an",
    "bai_toan",
    "kich_co",
    "sai_so",
    "thoi_gian_s",
    "bo_nho_byte",
    "ghi_chu",
]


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

    thieu_pc = [pa for pa in PHUONG_AN_LIST if pa not in cfg["phan_cong"]]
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


def ghi_csv(duong_dan: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with duong_dan.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _chuan_hoa_duong_dan(duong_dan_str: str) -> Path:
    p = Path(duong_dan_str)
    return p if p.is_absolute() else ROOT_DIR / p


def thuc_hien_mot_run(
    loai_tn: str,
    nhan_tham_so: str,
    phuong_an: str,
    bai_toan: BaiToan,
    seed: int,
    cfg: dict[str, Any],
    max_iter: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    tol = float(cfg["chay_chung"]["tol"])
    cfg_tt = cfg["tham_so_thuat_toan"]
    nguoi_pt = str(cfg["phan_cong"][phuong_an])

    kq, t_s, mem_b = do_thoi_gian_va_bo_nho(
        lambda: chay_thuat_toan(phuong_an, bai_toan, cfg_tt, tol=tol, max_iter=max_iter)
    )
    nguon = tach_nguon_sai_so(bai_toan, kq)
    t_moi_vong = t_s / kq.so_vong_lap if kq.so_vong_lap > 0 else float("nan")

    ghi_chu = (
        f"pt={nguoi_pt};loai_tn={loai_tn};tham_so={nhan_tham_so};"
        f"seed={seed};kappa={bai_toan.kappa:.4g};iter={kq.so_vong_lap};hoi_tu={kq.hoi_tu}"
    )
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
        "so_vong_lap": kq.so_vong_lap,
        "hoi_tu": int(kq.hoi_tu),
        "chuan_grad_cuoi": kq.chuan_grad_cuoi,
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
        **nguon,
    }
    return row_kq, row_ct, row_ss


def _tao_dong_tn_nghich(
    nhom_tn: str,
    rc: dict[str, Any],
    rs: dict[str, Any],
) -> dict[str, Any]:
    return {
        "nhom_tn": nhom_tn,
        "nhan_tham_so": rc["nhan_tham_so"],
        "phuong_an": rc["phuong_an"],
        "bai_toan": rc["bai_toan"],
        "kich_co": rc["kich_co"],
        "seed": rc["seed"],
        "kappa": rc["kappa"],
        "so_vong_lap": rc["so_vong_lap"],
        "hoi_tu": rc["hoi_tu"],
        "sai_so_tong": rs["sai_so_tong"],
        "sai_so_toi_uu": rs["sai_so_toi_uu"],
        "sai_so_lam_tron": rs["sai_so_lam_tron"],
        "san_lam_tron_ly_thuyet": rs["san_lam_tron_ly_thuyet"],
        "chuan_grad_cuoi": rc["chuan_grad_cuoi"],
        "thoi_gian_s": rc["thoi_gian_s"],
        "bo_nho_byte": rc["bo_nho_byte"],
    }


def chay_thuc_nghiem(
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    seeds: list[int] = [int(s) for s in cfg["chay_chung"]["seeds"]]
    max_iter_k = int(cfg["chay_chung"]["max_iter_quet_kappa"])
    max_iter_n = int(cfg["chay_chung"]["max_iter_quet_n"])

    cfg_chinh = cfg["thi_nghiem_chinh"]
    cfg_cum = cfg_chinh["gom_cum"]
    cfg_ridge = cfg_chinh["ridge"]
    cfg_nghich = cfg["thi_nghiem_nghich"]

    n_mac_dinh = int(cfg_chinh["n_mac_dinh"])
    kappa_n = float(cfg_chinh["kappa_khi_quet_n"])
    n_nghich = int(cfg_nghich["kich_thuoc_n"])
    kappa_xoay = float(cfg_nghich["kappa_xoay_truc"])
    kappa_cum_cao = float(cfg_nghich["kappa_gom_cum_cao"])
    max_iter_nghich = int(cfg_nghich["max_iter_nghich"])
    max_iter_cg_on_dinh = int(cfg_nghich["max_iter_cg_on_dinh"])

    ket_qua_rows: list[dict[str, Any]] = []
    chi_tiet_rows: list[dict[str, Any]] = []
    tach_ss_rows: list[dict[str, Any]] = []
    tn_nghich_rows: list[dict[str, Any]] = []

    def ghi_nhan(
        loai_tn: str,
        nhan_tham_so: str,
        phuong_an: str,
        bt: BaiToan,
        seed: int,
        max_iter: int,
        la_tn_nghich: bool = False,
    ) -> None:
        rk, rc, rs = thuc_hien_mot_run(loai_tn, nhan_tham_so, phuong_an, bt, seed, cfg, max_iter)
        ket_qua_rows.append(rk)
        chi_tiet_rows.append(rc)
        tach_ss_rows.append(rs)
        if la_tn_nghich:
            tn_nghich_rows.append(_tao_dong_tn_nghich(loai_tn, rc, rs))

    tong_seed = len(seeds)
    for idx, seed in enumerate(seeds, start=1):
        t_seed = time.perf_counter()

        # 1. Quét kappa trên bậc hai trải đều & gom cụm; quét độ lệch thang trên Ridge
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
                for pa in PHUONG_AN_LIST:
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
            for pa in PHUONG_AN_LIST:
                ghi_nhan("quet_kappa", f"lech_thang={sf:g}", pa, bt_ridge, seed, max_iter_k)

        # 2. Quét kích cỡ n (ước lượng độ phức tạp theo n)
        for n in cfg_chinh["n_list"]:
            ni = int(n)
            nhan_n = f"n={ni}"
            bt_deu_n = tao_bac_hai_trai_deu(ni, kappa_n, seed, xoay_truc=True)
            bt_ridge_n = tao_ridge_lech_thang(
                n=ni,
                seed=seed,
                m_ratio=float(cfg_ridge["m_ratio"]),
                lam=float(cfg_ridge["lam"]),
                rho=float(cfg_ridge["tuong_quan_rho"]),
                do_lech_thang=float(cfg_ridge["do_lech_thang_mac_dinh"]),
                nhieu_std=float(cfg_ridge["nhieu_std"]),
            )
            for bt in (bt_deu_n, bt_ridge_n):
                for pa in PHUONG_AN_LIST:
                    ghi_nhan("quet_n", nhan_n, pa, bt, seed, max_iter_n)

        # 3. Thí nghiệm nghịch
        bt_cheo = tao_bac_hai_trai_deu(n_nghich, kappa_xoay, seed, xoay_truc=False)
        bt_xoay = tao_bac_hai_trai_deu(n_nghich, kappa_xoay, seed, xoay_truc=True)
        bt_cum_cao = tao_bac_hai_gom_cum(
            n_nghich,
            kappa_cum_cao,
            seed,
            so_tri_rieng_lon=int(cfg_cum["so_tri_rieng_lon"]),
            do_nhieu_cum=float(cfg_cum["do_nhieu_cum"]),
        )
        for nhom_tn, nhan_ts, bt in (
            ("xoay_truc_adam", f"kappa={kappa_xoay:g}", bt_cheo),
            ("xoay_truc_adam", f"kappa={kappa_xoay:g}", bt_xoay),
            ("gom_cum_kappa_cao", f"kappa={kappa_cum_cao:g}", bt_cum_cao),
        ):
            for pa in PHUONG_AN_LIST:
                ghi_nhan(nhom_tn, nhan_ts, pa, bt, seed, max_iter_nghich, la_tn_nghich=True)

        # TN nghịch 2: CG ở kappa rất lớn (10^2 -> 10^8) vượt ngưỡng n bước do mất trực giao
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
                la_tn_nghich=True,
            )

        print(f"  [{idx}/{tong_seed}] Hoàn tất seed={seed} ({time.perf_counter() - t_seed:.2f}s)")

    return ket_qua_rows, chi_tiet_rows, tach_ss_rows, tn_nghich_rows


def tong_hop_do_phuc_tap(chi_tiet_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Độ dốc số vòng lặp theo kappa (chỉ hồi quy trên điểm hội tụ để tránh bẹt do max_iter)
    for ten_bt in ("bac_hai_trai_deu", "bac_hai_gom_cum", "ridge_lech_thang"):
        for pa in PHUONG_AN_LIST:
            tap_loc = [
                r for r in chi_tiet_rows
                if r["loai_tn"] == "quet_kappa" and r["bai_toan"] == ten_bt and r["phuong_an"] == pa
            ]
            if not tap_loc:
                continue
            hoi_tu_rows = [r for r in tap_loc if r["hoi_tu"] == 1 and r["so_vong_lap"] > 0]
            ty_le_ht = sum(r["hoi_tu"] for r in tap_loc) / len(tap_loc)

            if ten_bt == "ridge_lech_thang":
                # Ridge có kappa biến thiên theo seed -> hồi quy trực tiếp trên từng cặp (kappa, iter)
                xs = [float(r["kappa"]) for r in hoi_tu_rows]
                ys = [float(r["so_vong_lap"]) for r in hoi_tu_rows]
                bac_lt = float("nan")
            else:
                nhom: dict[str, list[tuple[float, float]]] = defaultdict(list)
                for r in hoi_tu_rows:
                    nhom[r["nhan_tham_so"]].append((float(r["kappa"]), float(r["so_vong_lap"])))
                cap = sorted(
                    ((float(np.mean([p[0] for p in ds])), float(np.mean([p[1] for p in ds]))) for ds in nhom.values()),
                    key=lambda item: item[0],
                )
                xs = [c[0] for c in cap]
                ys = [c[1] for c in cap]
                bac_lt = BAC_LY_THUYET_KAPPA[pa] if ten_bt == "bac_hai_trai_deu" else float("nan")

            reg = hoi_quy_log_log(xs, ys)
            rows.append(
                {
                    "dai_luong": "vong_lap_theo_kappa",
                    "bai_toan": ten_bt,
                    "phuong_an": pa,
                    "bac_ly_thuyet": bac_lt,
                    **reg,
                    "ty_le_hoi_tu": ty_le_ht,
                }
            )

    # Độ dốc thời gian, thời gian/vòng lặp, bộ nhớ làm việc và bộ nhớ bài toán theo n
    for ten_bt in ("bac_hai_trai_deu", "ridge_lech_thang"):
        nhom_mem_bt: dict[int, list[float]] = defaultdict(list)
        for pa in PHUONG_AN_LIST:
            tap_n = [
                r for r in chi_tiet_rows
                if r["loai_tn"] == "quet_n" and r["bai_toan"] == ten_bt and r["phuong_an"] == pa
            ]
            if not tap_n:
                continue
            ty_le_ht = sum(r["hoi_tu"] for r in tap_n) / len(tap_n)
            nhom_t: dict[int, list[float]] = defaultdict(list)
            nhom_tv: dict[int, list[float]] = defaultdict(list)
            nhom_m: dict[int, list[float]] = defaultdict(list)
            for r in tap_n:
                n_val = int(r["kich_co"])
                nhom_t[n_val].append(float(r["thoi_gian_s"]))
                if np.isfinite(r["thoi_gian_moi_vong_s"]) and r["thoi_gian_moi_vong_s"] > 0.0:
                    nhom_tv[n_val].append(float(r["thoi_gian_moi_vong_s"]))
                nhom_m[n_val].append(float(r["bo_nho_byte"]))
                if pa == PHUONG_AN_LIST[0]:
                    nhom_mem_bt[n_val].append(float(r["bo_nho_bai_toan_byte"]))

            ns = sorted(nhom_t.keys())
            reg_t = hoi_quy_log_log(ns, [float(np.mean(nhom_t[n])) for n in ns])
            ns_tv = sorted(nhom_tv.keys())
            reg_tv = hoi_quy_log_log(ns_tv, [float(np.mean(nhom_tv[n])) for n in ns_tv])
            reg_m = hoi_quy_log_log(ns, [float(np.mean(nhom_m[n])) for n in ns])

            rows.append(
                {
                    "dai_luong": "thoi_gian_theo_n",
                    "bai_toan": ten_bt,
                    "phuong_an": pa,
                    "bac_ly_thuyet": 2.0,
                    **reg_t,
                    "ty_le_hoi_tu": ty_le_ht,
                }
            )
            rows.append(
                {
                    "dai_luong": "thoi_gian_moi_vong_theo_n",
                    "bai_toan": ten_bt,
                    "phuong_an": pa,
                    "bac_ly_thuyet": 2.0,
                    **reg_tv,
                    "ty_le_hoi_tu": ty_le_ht,
                }
            )
            rows.append(
                {
                    "dai_luong": "bo_nho_lam_viec_theo_n",
                    "bai_toan": ten_bt,
                    "phuong_an": pa,
                    "bac_ly_thuyet": 1.0,
                    **reg_m,
                    "ty_le_hoi_tu": ty_le_ht,
                }
            )

        if nhom_mem_bt:
            ns_bt = sorted(nhom_mem_bt.keys())
            reg_bt = hoi_quy_log_log(ns_bt, [float(np.mean(nhom_mem_bt[n])) for n in ns_bt])
            rows.append(
                {
                    "dai_luong": "bo_nho_bai_toan_theo_n",
                    "bai_toan": ten_bt,
                    "phuong_an": "du_lieu_bai_toan",
                    "bac_ly_thuyet": 2.0,
                    **reg_bt,
                    "ty_le_hoi_tu": 1.0,
                }
            )

    return rows


def tong_hop_khoang_tin_cay(
    chi_tiet_rows: list[dict[str, Any]],
    muc_tin_cay: float,
    n_boot: int,
    boot_seed: int,
) -> list[dict[str, Any]]:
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


def _tinh_yerr_log(means: np.ndarray, lows: np.ndarray, highs: np.ndarray) -> np.ndarray:
    """Tính biên sai số an toàn trên trục log để cận dưới luôn dương."""
    lo_an_toan = np.maximum(lows, means * 0.2)
    err_lo = np.maximum(means - lo_an_toan, 0.0)
    err_hi = np.maximum(highs - means, 0.0)
    return np.vstack([err_lo, err_hi])


def ve_bieu_do(
    out_dir: Path,
    chi_tiet: list[dict[str, Any]],
    tn_nghich: list[dict[str, Any]],
    tach_ss: list[dict[str, Any]],
    muc_tin_cay: float,
) -> None:
    # Hình 1: Số vòng lặp theo kappa trên cả 3 họ bài toán
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    cau_hinh_panel = [
        (axes[0], "bac_hai_trai_deu", "Bậc hai phổ trải đều"),
        (axes[1], "bac_hai_gom_cum", "Bậc hai phổ gom cụm"),
        (axes[2], "ridge_lech_thang", "Ridge lệch thang & tương quan"),
    ]
    gd_neo: tuple[float, float] | None = None
    cg_neo: tuple[float, float] | None = None

    for ax, ten_bt, tieu_de in cau_hinh_panel:
        for pa in PHUONG_AN_LIST:
            nhom: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in chi_tiet:
                if r["loai_tn"] == "quet_kappa" and r["bai_toan"] == ten_bt and r["phuong_an"] == pa and r["so_vong_lap"] > 0:
                    nhom[str(r["nhan_tham_so"])].append(r)
            if not nhom:
                continue

            diem = []
            for ds in nhom.values():
                k_tb = float(np.mean([float(x["kappa"]) for x in ds]))
                it_vals = [float(x["so_vong_lap"]) for x in ds]
                tk = khoang_tin_cay_t(it_vals, muc_tin_cay=muc_tin_cay)
                ty_le_ht = float(np.mean([int(x["hoi_tu"]) for x in ds]))
                diem.append((k_tb, float(tk["trung_binh"]), float(tk["ci_thap"]), float(tk["ci_cao"]), ty_le_ht))
            diem.sort(key=lambda item: item[0])

            ks = np.array([d[0] for d in diem], dtype=np.float64)
            ms = np.array([d[1] for d in diem], dtype=np.float64)
            los = np.array([d[2] for d in diem], dtype=np.float64)
            his = np.array([d[3] for d in diem], dtype=np.float64)
            hts = np.array([d[4] for d in diem], dtype=np.float64)

            yerr = _tinh_yerr_log(ms, los, his)
            ax.errorbar(ks, ms, yerr=yerr, color=MAU_PHUONG_AN[pa], linewidth=1.6, capsize=3, label=pa)
            # Ký hiệu đặc cho hội tụ đủ 100% seed, rỗng nếu có seed chạm trần max_iter
            mask_du = hts >= 1.0 - 1e-12
            if np.any(mask_du):
                ax.loglog(ks[mask_du], ms[mask_du], linestyle="none", marker="o", color=MAU_PHUONG_AN[pa], markersize=6)
            if np.any(~mask_du):
                ax.loglog(
                    ks[~mask_du],
                    ms[~mask_du],
                    linestyle="none",
                    marker="o",
                    markerfacecolor="white",
                    markeredgecolor=MAU_PHUONG_AN[pa],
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
                ax.loglog(k_ref, gd_neo[1] * (k_ref / gd_neo[0]) ** 1.0, ":", color="#888888", label=r"Tham chiếu $\propto \kappa$")
            if cg_neo is not None:
                ax.loglog(k_ref, cg_neo[1] * (k_ref / cg_neo[0]) ** 0.5, "--", color="#444444", label=r"Tham chiếu $\propto \kappa^{0.5}$")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(tieu_de)
        ax.set_xlabel(r"Số điều kiện $\kappa$ (TB theo nhóm)")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Số vòng lặp TB (chấm rỗng: chưa hội tụ hết)")
    axes[0].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "hinh_vong_lap_theo_kappa.png", dpi=160)
    plt.close(fig)

    # Hình 2: Thời gian mỗi vòng lặp, tổng thời gian và bộ nhớ theo n (bac_hai_trai_deu)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    neo_tv: tuple[float, float] | None = None
    neo_m: tuple[float, float] | None = None
    nhom_mem_bt: dict[int, list[float]] = defaultdict(list)

    for pa in PHUONG_AN_LIST:
        nhom_t: dict[int, list[float]] = defaultdict(list)
        nhom_tv: dict[int, list[float]] = defaultdict(list)
        nhom_m: dict[int, list[float]] = defaultdict(list)
        for r in chi_tiet:
            if r["loai_tn"] == "quet_n" and r["bai_toan"] == "bac_hai_trai_deu" and r["phuong_an"] == pa:
                n_val = int(r["kich_co"])
                if r["thoi_gian_s"] > 0.0:
                    nhom_t[n_val].append(float(r["thoi_gian_s"]))
                if np.isfinite(r["thoi_gian_moi_vong_s"]) and r["thoi_gian_moi_vong_s"] > 0.0:
                    nhom_tv[n_val].append(float(r["thoi_gian_moi_vong_s"]))
                if r["bo_nho_byte"] > 0:
                    nhom_m[n_val].append(float(r["bo_nho_byte"]))
                if pa == PHUONG_AN_LIST[0]:
                    nhom_mem_bt[n_val].append(float(r["bo_nho_bai_toan_byte"]))

        if nhom_tv:
            ns = sorted(nhom_tv.keys())
            ys = [float(np.mean(nhom_tv[n])) for n in ns]
            axes[0].loglog(ns, ys, marker="o", color=MAU_PHUONG_AN[pa], label=pa)
            if pa == "gd_co_dinh":
                neo_tv = (float(ns[0]), ys[0])
        if nhom_t:
            ns = sorted(nhom_t.keys())
            axes[1].loglog(ns, [float(np.mean(nhom_t[n])) for n in ns], marker="o", color=MAU_PHUONG_AN[pa], label=pa)
        if nhom_m:
            ns = sorted(nhom_m.keys())
            ys_m = [float(np.mean(nhom_m[n])) for n in ns]
            axes[2].loglog(ns, ys_m, marker="s", color=MAU_PHUONG_AN[pa], label=f"{pa} (làm việc)")
            if pa == "gd_co_dinh":
                neo_m = (float(ns[0]), ys_m[0])

    if nhom_mem_bt:
        ns_bt = sorted(nhom_mem_bt.keys())
        axes[2].loglog(
            ns_bt,
            [float(np.mean(nhom_mem_bt[n])) for n in ns_bt],
            linestyle="--",
            marker="^",
            color="black",
            label="Dữ liệu bài toán A, b",
        )
        n_ref = np.geomspace(ns_bt[0], ns_bt[-1], 20)
        if neo_tv is not None:
            axes[0].loglog(n_ref, neo_tv[1] * (n_ref / neo_tv[0]) ** 2.0, ":", color="#444444", label=r"Tham chiếu $\propto n^2$")
        if neo_m is not None:
            axes[2].loglog(n_ref, neo_m[1] * (n_ref / neo_m[0]) ** 1.0, ":", color="#666666", label=r"Tham chiếu $\propto n$")

    axes[0].set_title("Thời gian mỗi vòng lặp theo n")
    axes[0].set_ylabel("Thời gian/vòng lặp (giây)")
    axes[1].set_title("Tổng thời gian chạy theo n")
    axes[1].set_ylabel("Tổng thời gian (giây)")
    axes[2].set_title("Bộ nhớ đỉnh: làm việc vs dữ liệu")
    axes[2].set_ylabel("Bộ nhớ (byte)")
    for ax in axes:
        ax.set_xlabel("Kích cỡ n")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "hinh_chi_phi_theo_n.png", dpi=160)
    plt.close(fig)

    # Hình 3: Thí nghiệm nghịch (xoay trục cho Adam + mất trực giao cho CG)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    labels = ["Đường chéo\n(không xoay)", r"Xoay trục $Q\Lambda Q^\top$"]
    x_pos = np.arange(len(labels))
    width = 0.2
    co_duong = False
    for i, pa in enumerate(PHUONG_AN_LIST):
        vals = []
        for bt_name in ("bac_hai_duong_cheo", "bac_hai_trai_deu"):
            it = [
                float(r["so_vong_lap"])
                for r in tn_nghich
                if r["nhom_tn"] == "xoay_truc_adam" and r["bai_toan"] == bt_name and r["phuong_an"] == pa
            ]
            v = float(np.mean(it)) if it else float("nan")
            if np.isfinite(v) and v > 0.0:
                co_duong = True
            else:
                v = float("nan")
            vals.append(v)
        axes[0].bar(x_pos + (i - 1.5) * width, vals, width, label=pa, color=MAU_PHUONG_AN[pa])
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(labels)
    if co_duong:
        axes[0].set_yscale("log")
    axes[0].set_ylabel("Số vòng lặp trung bình (log)")
    axes[0].set_title("TN nghịch 1: Xoay trục phá lợi thế Adam")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)

    nhom_cg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in tn_nghich:
        if r["nhom_tn"] == "cg_mat_truc_giao" and r["so_vong_lap"] > 0:
            nhom_cg[str(r["nhan_tham_so"])].append(r)
    if nhom_cg:
        diem_cg = []
        for ds in nhom_cg.values():
            k_tb = float(np.mean([float(x["kappa"]) for x in ds]))
            tk = khoang_tin_cay_t([float(x["so_vong_lap"]) for x in ds], muc_tin_cay=muc_tin_cay)
            diem_cg.append((k_tb, float(tk["trung_binh"]), float(tk["ci_thap"]), float(tk["ci_cao"])))
        diem_cg.sort(key=lambda item: item[0])
        ks = np.array([d[0] for d in diem_cg], dtype=np.float64)
        ms = np.array([d[1] for d in diem_cg], dtype=np.float64)
        yerr = _tinh_yerr_log(ms, np.array([d[2] for d in diem_cg]), np.array([d[3] for d in diem_cg]))
        axes[1].errorbar(ks, ms, yerr=yerr, marker="o", color=MAU_PHUONG_AN["cg"], capsize=3, label="Vòng lặp CG thực đo")
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        n_ref = next(int(r["kich_co"]) for r in tn_nghich if r["nhom_tn"] == "cg_mat_truc_giao")
        axes[1].axhline(n_ref, color="black", linestyle="--", label=f"Ngưỡng lý thuyết n = {n_ref}")
    axes[1].set_xlabel(r"Số điều kiện $\kappa$")
    axes[1].set_ylabel("Số vòng lặp CG")
    axes[1].set_title("TN nghịch 2: CG vượt n bước do mất trực giao")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "hinh_thi_nghiem_nghich.png", dpi=160)
    plt.close(fig)

    # Hình 4: Tách nguồn sai số (CG trên bậc hai trải đều & Ridge lệch thang)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)
    for ax, ten_bt, tieu_de in (
        (axes[0], "bac_hai_trai_deu", "Bậc hai trải đều (CG)"),
        (axes[1], "ridge_lech_thang", "Ridge: phương trình chuẩn vs SVD (CG)"),
    ):
        nhom_ss: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in tach_ss:
            if r["loai_tn"] == "quet_kappa" and r["bai_toan"] == ten_bt and r["phuong_an"] == "cg":
                nhom_ss[str(r["nhan_tham_so"])].append(r)
        if not nhom_ss:
            continue
        diem = []
        for ds in nhom_ss.values():
            diem.append(
                (
                    float(np.mean([float(x["kappa"]) for x in ds])),
                    float(np.mean([max(float(x["sai_so_tong"]), 1e-18) for x in ds])),
                    float(np.mean([max(float(x["sai_so_toi_uu"]), 1e-18) for x in ds])),
                    float(np.mean([max(float(x["sai_so_lam_tron"]), 1e-18) for x in ds])),
                    float(np.mean([max(float(x["san_lam_tron_ly_thuyet"]), 1e-18) for x in ds])),
                )
            )
        diem.sort(key=lambda item: item[0])
        ks = [d[0] for d in diem]
        ax.loglog(ks, [d[1] for d in diem], "o-", label=r"Tổng sai số $\|x - x^\star\|/\|x^\star\|$")
        ax.loglog(ks, [d[2] for d in diem], "s--", label=r"Sai số tối ưu $\|x - x_{\mathrm{solve}}\|/\|x^\star\|$")
        ax.loglog(ks, [d[3] for d in diem], "^--", label=r"Sai số làm tròn $\|x_{\mathrm{solve}} - x^\star\|/\|x^\star\|$")
        ax.loglog(ks, [d[4] for d in diem], ":", color="black", label=r"Sàn lý thuyết $\kappa \cdot \varepsilon$" + " (máy)")
        ax.set_xlabel(r"Số điều kiện $\kappa$ (TB theo nhóm)")
        ax.set_title(tieu_de)
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Sai số tương đối")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "hinh_tach_sai_so.png", dpi=160)
    plt.close(fig)


def in_tom_tat(
    ket_qua_rows: list[dict[str, Any]],
    chi_tiet_rows: list[dict[str, Any]],
    do_phuc_tap_rows: list[dict[str, Any]],
    tong_thoi_gian_s: float,
    out_dir: Path,
) -> None:
    print(f"\nHoàn tất sau {tong_thoi_gian_s:.2f}s | {len(ket_qua_rows)} lượt chạy -> {out_dir}")
    print("Tỷ lệ hội tụ (quet_kappa, bac_hai_trai_deu):")
    for pa in PHUONG_AN_LIST:
        ds = [
            r for r in chi_tiet_rows
            if r["loai_tn"] == "quet_kappa" and r["bai_toan"] == "bac_hai_trai_deu" and r["phuong_an"] == pa
        ]
        if not ds:
            continue
        so_ht = sum(int(r["hoi_tu"]) for r in ds)
        doc_row = next(
            (
                d for d in do_phuc_tap_rows
                if d["dai_luong"] == "vong_lap_theo_kappa"
                and d["bai_toan"] == "bac_hai_trai_deu"
                and d["phuong_an"] == pa
            ),
            None,
        )
        doc_str = f"{doc_row['do_doc']:.3f} (R^2={doc_row['r2']:.3f})" if doc_row and np.isfinite(doc_row["do_doc"]) else "N/A"
        print(f"  - {pa:10s}: {so_ht:2d}/{len(ds):2d} hội tụ | độ dốc vòng lặp theo kappa = {doc_str}")


def main() -> None:
    t_bat_dau = time.perf_counter()
    parser = argparse.ArgumentParser(description="Chạy toàn bộ thí nghiệm đề tài B1.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Đường dẫn tới tệp config.yaml")
    args = parser.parse_args()

    cfg_path = _chuan_hoa_duong_dan(args.config)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    kiem_tra_cau_hinh(cfg)

    out_dir = _chuan_hoa_duong_dan(cfg["chay_chung"]["ket_qua_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in cfg["chay_chung"]["seeds"]]
    muc_tin_cay = float(cfg["chay_chung"].get("muc_tin_cay", 0.95))
    n_boot = int(cfg["chay_chung"].get("bootstrap_lap", 2000))

    print(f"Bắt đầu chạy thực nghiệm B1 ({len(seeds)} seeds) từ {cfg_path.name}...")
    ket_qua_rows, chi_tiet_rows, tach_ss_rows, tn_nghich_rows = chay_thuc_nghiem(cfg)
    do_phuc_tap_rows = tong_hop_do_phuc_tap(chi_tiet_rows)
    kci_rows = tong_hop_khoang_tin_cay(
        chi_tiet_rows,
        muc_tin_cay=muc_tin_cay,
        n_boot=n_boot,
        boot_seed=seeds[0] + 1000,
    )

    ghi_csv(out_dir / "ket_qua.csv", ket_qua_rows, COT_KET_QUA_BAT_BUOC)
    ghi_csv(
        out_dir / "chi_tiet_thuc_nghiem.csv",
        chi_tiet_rows,
        [
            "loai_tn", "nhan_tham_so", "phuong_an", "nguoi_phu_trach", "bai_toan", "kich_co",
            "seed", "kappa", "so_vong_lap", "hoi_tu", "chuan_grad_cuoi", "sai_so_tong",
            "thoi_gian_s", "thoi_gian_moi_vong_s", "bo_nho_byte", "bo_nho_bai_toan_byte",
        ],
    )
    ghi_csv(
        out_dir / "tach_sai_so.csv",
        tach_ss_rows,
        [
            "loai_tn", "nhan_tham_so", "phuong_an", "bai_toan", "kich_co", "seed", "kappa",
            "sai_so_tong", "sai_so_toi_uu", "sai_so_lam_tron",
            "phan_du_tuong_doi", "can_tren_dieu_kien", "san_lam_tron_ly_thuyet",
        ],
    )
    ghi_csv(
        out_dir / "do_phuc_tap.csv",
        do_phuc_tap_rows,
        [
            "dai_luong", "bai_toan", "phuong_an", "bac_ly_thuyet",
            "do_doc", "he_so_chan", "r2", "sai_so_chuan_doc", "so_diem", "ty_le_hoi_tu",
        ],
    )
    ghi_csv(
        out_dir / "khoang_tin_cay.csv",
        kci_rows,
        [
            "loai_tn", "bai_toan", "kich_co", "nhan_tham_so", "kappa_tb", "phuong_an", "chi_so",
            "trung_binh", "do_lech_chuan", "ci_t_thap", "ci_t_cao",
            "ci_boot_thap", "ci_boot_cao", "n_mau", "ty_le_hoi_tu", "gia_dinh",
        ],
    )
    ghi_csv(
        out_dir / "thi_nghiem_nghich.csv",
        tn_nghich_rows,
        [
            "nhom_tn", "nhan_tham_so", "phuong_an", "bai_toan", "kich_co", "seed", "kappa",
            "so_vong_lap", "hoi_tu", "sai_so_tong", "sai_so_toi_uu", "sai_so_lam_tron",
            "san_lam_tron_ly_thuyet", "chuan_grad_cuoi", "thoi_gian_s", "bo_nho_byte",
        ],
    )
    luu_thong_tin_moi_truong(out_dir / "env_info.json")
    ve_bieu_do(out_dir, chi_tiet_rows, tn_nghich_rows, tach_ss_rows, muc_tin_cay=muc_tin_cay)

    in_tom_tat(ket_qua_rows, chi_tiet_rows, do_phuc_tap_rows, time.perf_counter() - t_bat_dau, out_dir)


if __name__ == "__main__":
    main()
