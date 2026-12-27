"""Sinh report/so_lieu.tex: mọi con số đo được mà báo cáo dùng, đọc thẳng từ results/.

Chạy tại thư mục gốc đồ án, sau mỗi lần chạy lại run_all.py:
    python scripts/tao_so_lieu_bao_cao.py
rồi biên dịch lại report/Nhom05_BaoCao.tex. Không sửa tay so_lieu.tex.

Cuối màn hình, script kiểm lại các nhận định về thời gian viết trong báo cáo. Dòng nào
ghi [SAI] nghĩa là số liệu mới không còn ủng hộ câu đó, cần sửa lời văn ở mục được nêu.
"""

from __future__ import annotations

import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")  # tránh lỗi khi cửa sổ lệnh không in được tiếng Việt

GOC = Path(__file__).resolve().parent.parent
KQ = GOC / "results"
RA = GOC / "report" / "so_lieu.tex"

TT = {"gd_co_dinh": "gd", "nesterov": "nes", "cg": "cg", "lbfgs": "lb"}
BT = {
    "bac_hai_trai_deu": "trai",
    "bac_hai_gom_cum": "cum",
    "ridge_lech_thang": "ridge",
    "logistic_l2": "log",
}
THU_TU = ["gd", "nes", "cg", "lb"]

lenh: dict[str, str] = {}


def doc(ten: str) -> list[dict[str, str]]:
    with (KQ / ten).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------- Định dạng số kiểu Việt Nam (dấu phẩy thập phân) ----------
def tp(x: float, so_le: int) -> str:
    return f"{x:.{so_le}f}".replace(".", ",")


def nguyen(x: float) -> str:
    return f"{x:,.0f}".replace(",", r"\,")


def vong(x: float) -> str:
    if x >= 1000:
        return nguyen(x)
    s = tp(x, 1)
    return s[:-2] if s.endswith(",0") else s


def ba_cs(x: float) -> str:
    """Ba chữ số có nghĩa."""
    if x == 0:
        return "0"
    le = max(0, 2 - math.floor(math.log10(abs(x))))
    return tp(x, le) if x < 1000 else nguyen(x)


def lan(x: float) -> str:
    return tp(x, 1) if x < 100 else nguyen(x)


def mu10(x: float) -> str:
    e = math.floor(math.log10(abs(x)))
    a = x / 10**e
    if round(a, 1) >= 10:
        a, e = a / 10, e + 1
    return rf"\ensuremath{{{tp(a, 1).replace(',', '{,}')}\cdot 10^{{{e}}}}}"


def dat(khoa: str, gia_tri: str) -> None:
    lenh[khoa] = gia_tri


def tb(ds: list[float]) -> float:
    return sum(ds) / len(ds)


ct = doc("chi_tiet_thuc_nghiem.csv")
ktc = doc("khoang_tin_cay.csv")
dpt = doc("do_phuc_tap.csv")
nghich = doc("thi_nghiem_nghich.csv")
kq = doc("ket_qua.csv")

# ---------- 1. Trung bình, khoảng tin cậy: khoang_tin_cay.csv ----------
V: dict[tuple[str, str, str], float] = {}  # số vòng
T: dict[tuple[str, str, str], float] = {}  # thời gian (ms)
BIEN: dict[tuple[str, str, str], float] = {}
HT: dict[tuple[str, str, str], float] = {}
for r in ktc:
    if r["loai_tn"] not in ("quet_kappa", "quet_n", "nesterov_sai_mu", "cg_mat_truc_giao"):
        continue
    a, ts = TT[r["phuong_an"]], r["nhan_tham_so"].split("=")[1]
    if r["loai_tn"] == "quet_kappa":
        b = BT[r["bai_toan"]]
    elif r["loai_tn"] == "quet_n":
        b = "n" + BT[r["bai_toan"]]
    elif r["loai_tn"] == "nesterov_sai_mu":
        b = "saimu"
    else:
        b = "cgon"
    k = (a, b, ts)
    m = float(r["trung_binh"])
    HT[k] = float(r["ty_le_hoi_tu"])
    ten = "/".join(k)
    if r["chi_so"] == "so_vong_lap":
        V[k] = m
        BIEN[k] = float(r["ci_t_cao"]) - m
        dat(f"v/{ten}", vong(m))
    elif r["chi_so"] == "thoi_gian_s":
        T[k] = m * 1e3
        dat(f"t/{ten}", ba_cs(m * 1e3))
    else:
        dat(f"e/{ten}", mu10(m))
        dat(f"ephantram/{ten}", ba_cs(m * 100))

# ---------- 2. Số điều kiện trung bình ----------
KAP: dict[tuple[str, str], float] = {}
for r in ktc:
    if r["loai_tn"] in ("quet_kappa", "quet_n"):
        b = ("n" if r["loai_tn"] == "quet_n" else "") + BT[r["bai_toan"]]
        ts = r["nhan_tham_so"].split("=")[1]
        KAP[b, ts] = float(r["kappa_tb"])
        dat(f"kappa/{b}/{ts}", vong(KAP[b, ts]) if KAP[b, ts] < 100 else nguyen(KAP[b, ts]) if KAP[b, ts] < 1000 else nguyen(round(KAP[b, ts], -1)))
gom = defaultdict(set)
for r in kq:
    m = re.search(r"tham_so=lam=([\d.]+);seed=(\d+);.*kappa_tai_nghiem=([\d.e+]+)", r["ghi_chu"])
    if m:
        gom[m[1]].add((m[2], float(m[3])))
for lam, s in gom.items():
    dat(f"kappasao/{lam}", nguyen(round(tb([x for _, x in s]), -1)))

# ---------- 3. So cặp theo hạt giống: thuật toán A nhanh hơn B ở mấy hạt giống ----------
theo_seed: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
t_vong: dict[tuple[str, str, int], list[float]] = defaultdict(list)
bo_nho: dict[tuple[str, str, int], float] = {}
bo_nho_bt: dict[tuple[str, int], float] = {}
for r in ct:
    if r["phuong_an"] not in TT:
        continue
    a = TT[r["phuong_an"]]
    if r["loai_tn"] in ("quet_kappa", "quet_n"):
        b = ("n" if r["loai_tn"] == "quet_n" else "") + BT[r["bai_toan"]]
        theo_seed[b, r["nhan_tham_so"].split("=")[1], r["seed"]][a] = float(r["thoi_gian_s"])
    if r["loai_tn"] == "quet_n":
        b, n = BT[r["bai_toan"]], int(r["kich_co"])
        t_vong[a, b, n].append(float(r["thoi_gian_moi_vong_s"]))
        bo_nho[a, b, n] = float(r["bo_nho_byte"])
        bo_nho_bt[b, n] = float(r["bo_nho_bai_toan_byte"])
SEEDS = sorted({k[2] for k in theo_seed})
CAP: dict[tuple[str, str, str, str], int] = {}
NHANH: dict[tuple[str, str], str] = {}  # thuật toán nhanh nhất ở >= 4/5 hạt giống
for b, ts in {k[:2] for k in theo_seed}:
    for x in THU_TU:
        for y in THU_TU:
            if x != y:
                CAP[x, y, b, ts] = sum(theo_seed[b, ts, s][x] < theo_seed[b, ts, s][y] for s in SEEDS)
                dat(f"cap/{x}/{y}/{b}/{ts}", f"{CAP[x, y, b, ts]}/{len(SEEDS)}")
    dem = [min(theo_seed[b, ts, s], key=theo_seed[b, ts, s].get) for s in SEEDS]
    for x in THU_TU:
        if dem.count(x) >= 0.8 * len(SEEDS):
            NHANH[b, ts] = x

lech = []
nhom_t = defaultdict(list)
for (b, ts, _), d in theo_seed.items():
    for a, v in d.items():
        nhom_t[a, b, ts].append(v)
lech = sorted(max(v) / min(v) for v in nhom_t.values())
dat("nhieu/min", tp(lech[0], 1))
dat("nhieu/max", tp(lech[-1], 1))
n2 = len(lech)
dat("nhieu/giua", tp((lech[(n2 - 1) // 2] + lech[n2 // 2]) / 2, 1))

# ---------- 4. Độ dốc: do_phuc_tap.csv ----------
D: dict[tuple[str, str, str], float] = {}
for r in dpt:
    if r["phuong_an"] not in TT:
        dat(f"dbt/{BT[r['bai_toan']]}", tp(float(r["do_doc"]), 2))
        continue
    dl = {
        "vong_lap_theo_kappa": "dv",
        "thoi_gian_theo_n": "dt",
        "thoi_gian_moi_vong_theo_n": "dtv",
        "bo_nho_lam_viec_theo_n": "dm",
    }[r["dai_luong"]]
    k = (dl, TT[r["phuong_an"]], BT[r["bai_toan"]])
    D[k] = float(r["do_doc"])
    le = 3 if dl == "dv" else 2
    dat("/".join(k), tp(D[k], le))
    dat("se/" + "/".join(k), tp(float(r["sai_so_chuan_doc"]), le))
    dat("r2/" + "/".join(k), tp(float(r["r2"]), 3))
DC: dict[tuple[str, str], float] = {}
for a in THU_TU:
    for b in ("trai", "ridge"):
        DC[a, b] = math.log2(tb(t_vong[a, b, 800]) / tb(t_vong[a, b, 400]))
        dat(f"dcuoi/{a}/{b}", tp(DC[a, b], 2))
        for n in (100, 200, 400, 800):
            dat(f"tv/{a}/{b}/{n}", ba_cs(tb(t_vong[a, b, n]) * 1e6))
            dat(f"m/{a}/{b}/{n}", tp(bo_nho[a, b, n] / 1000, 1))
        # Bộ nhớ = p vectơ n phần tử + hằng số; p lấy từ hai cỡ lớn nhất
        doc_b = (bo_nho[a, b, 800] - bo_nho[a, b, 400]) / 400
        dat(f"vecto/{a}/{b}", nguyen(doc_b / 8))
        dat(f"hangso/{a}/{b}", tp((bo_nho[a, b, 800] - 800 * doc_b) / 1000, 1))
for (b, n), v in bo_nho_bt.items():
    dat(f"mbt/{b}/{n}", tp(v / 1e6, 2))
dat("tilenho/lb", tp(100 * bo_nho["lb", "trai", 800] / bo_nho_bt["trai", 800], 1))


# ---------- 5. Tỉ số dùng trong lời văn ----------
def tl(ten: str, x: float) -> None:
    dat(f"r/{ten}", lan(x))


# Quét tol (tach_sai_so.csv): tỉ số vòng khi kappa tăng từ 100 lên 10^4
quet = defaultdict(list)
for r in doc("tach_sai_so.csv"):
    if r["loai_tn"] == "quet_tol":
        quet[TT[r["phuong_an"]], float(r["tol"]), float(r["kappa"])].append(float(r["so_vong_lap"]))
for e in (1e-4, 1e-6):
    tl(f"quettol_gd/{e:.0e}", tb(quet["gd", e, 1e4]) / tb(quet["gd", e, 1e2]))
dat("quettol/gd/1e4", nguyen(tb(quet["gd", 1e-6, 1e4])))

for a in THU_TU:
    tl(f"kappa100/{a}", V[a, "trai", "1000"] / V[a, "trai", "10"])
    tl(f"ridge/{a}", V[a, "ridge", "40"] / V[a, "ridge", "1"])
    tl(f"trai_cum/{a}", V[a, "trai", "3000"] / V[a, "cum", "3000"])
    dat(f"r/cum_tang/{a}", nguyen(100 * (V[a, "cum", "3000"] / V[a, "trai", "3000"] - 1)))
for lam in ("1", "0.1", "0.01"):
    tl(f"log_t_cg_lb/{lam}", T["cg", "log", lam] / T["lb", "log", lam])
    tl(f"log_v_gd_lb/{lam}", V["gd", "log", lam] / V["lb", "log", lam])
    tl(f"log_v_nes_lb/{lam}", V["nes", "log", lam] / V["lb", "log", lam])
ti_log = [T["cg", "log", x] / T["lb", "log", x] for x in ("1", "0.1", "0.01")]
tl("log_t_cg_lb/min", min(ti_log))
tl("log_t_cg_lb/max", max(ti_log))
for n in (100, 800):
    tl(f"tv_cg_nes/{n}", tb(t_vong["cg", "trai", n]) / tb(t_vong["nes", "trai", n]))
dat("dcuoi/min/ridge", tp(min(DC[a, "ridge"] for a in THU_TU), 2))
dat("dcuoi/max/ridge", tp(max(DC[a, "ridge"] for a in THU_TU), 2))
tl("saimu/0.01", V["nes", "saimu", "0.01"] / V["nes", "saimu", "1"])
tl("saimu/10", V["nes", "saimu", "10"] / V["nes", "saimu", "1"])
tl("gd_nes/3000", V["gd", "trai", "3000"] / V["nes", "trai", "3000"])
tl("gd_nes/10", V["gd", "trai", "10"] / V["nes", "trai", "10"])
tl("cum_t_lb_cg", T["lb", "cum", "3000"] / T["cg", "cum", "3000"])
tl("cum_v_lb_cg", V["lb", "cum", "3000"] / V["cg", "cum", "3000"])
tl("ridge_v_lb_cg", V["lb", "ridge", "40"] / V["cg", "ridge", "40"])
tl("ridge_t_lb_cg", T["lb", "ridge", "40"] / T["cg", "ridge", "40"])
tl("tv_lb_gd/trai", tb(t_vong["lb", "trai", 800]) / tb(t_vong["gd", "trai", 800]))
tl("tv_lb_gd/ridge", tb(t_vong["lb", "ridge", 800]) / tb(t_vong["gd", "ridge", 800]))
for s in ("5", "15", "40"):
    x = float(s)
    tl(f"kappa_ridge/{s}", KAP["ridge", s] / KAP["ridge", "1"])
    tl(f"lythuyet_s2/{s}", (x * x - 1) / (2 * math.log(x)))
    tl(f"s2/{s}", x * x)

# ---------- 5b. Mục 1 và 3: Newton, tách nguồn sai số ----------
newton = [
    (int(m[1]), float(m[2]))
    for r in kq
    if (m := re.search(r"newton_buoc=(\d+);newton_grad=([\d.e+-]+)", r["ghi_chu"]))
]
dat("newton/min", str(min(b for b, _ in newton)))
dat("newton/max", str(max(b for b, _ in newton)))
dat("newton/grad", mu10(max(g for _, g in newton)))

tach = doc("tach_sai_so.csv")
nguon: dict[tuple, list[float]] = defaultdict(list)
for r in tach:
    ts = r["nhan_tham_so"].split("=")[1]
    if r["loai_tn"] in ("quet_kappa", "cg_mat_truc_giao") and r["bai_toan"] == "bac_hai_trai_deu" and r["phuong_an"] == "cg":
        for cot, ten in (("sai_so_toi_uu", "tu"), ("sai_so_lam_tron", "lt"),
                         ("can_tren_dieu_kien", "can"), ("san_lam_tron_ly_thuyet", "san")):
            nguon["ng", f"{float(r['kappa']):.0e}", ten].append(float(r[cot]))
    elif r["loai_tn"] == "quet_tol":
        nguon["qt", TT[r["phuong_an"]], f"{float(r['kappa']):.0e}", f"{float(r['tol']):.0e}"].append(float(r["sai_so_tong"]))
    elif r["loai_tn"] == "ridge_normal_vs_svd":
        nguon["nv", f"{float(ts):.0e}", "ss"].append(float(r["sai_so_tong"]))
        nguon["nv", f"{float(ts):.0e}", "kappa"].append(float(r["kappa"]))
for k, v in nguon.items():
    dat("/".join(k), mu10(tb(v)))
    dat("pt/" + "/".join(k), ba_cs(100 * tb(v)) if 1e-5 < tb(v) < 1e4 else "?")
co_can = [r for r in tach if r["can_tren_dieu_kien"] not in ("", "nan")]
vuot_can = sum(float(r["sai_so_tong"]) > float(r["can_tren_dieu_kien"]) for r in co_can)
dat("can/so", nguyen(len(co_can)))

# ---------- 5c. Mục 7: khoảng tin cậy ----------
for cs, ten in {"so_vong_lap": "vong", "thoi_gian_s": "tg", "sai_so_tong": "ss"}.items():
    nhom = [r for r in ktc if r["chi_so"] == cs]
    dat(f"ktc/am/{ten}", str(sum(float(r["ci_t_thap"]) < 0 for r in nhom)))
    dat(f"ktc/khong/{ten}", str(sum(float(r["do_lech_chuan"]) == 0 for r in nhom)))
    dat(f"ktc/so/{ten}", str(len(nhom)))
rong = sorted(
    (float(r["ci_boot_cao"]) - float(r["ci_boot_thap"])) / (float(r["ci_t_cao"]) - float(r["ci_t_thap"]))
    for r in ktc if float(r["do_lech_chuan"]) > 0
)
dat("ktc/tilerong", tp(rong[len(rong) // 2], 2))

# Tỉ số thời gian A/B theo cặp: khoảng Student-t cho hiệu log trong từng hạt giống
T975 = {3: 3.1824, 4: 2.7764}
SC: dict[tuple[str, str, str, str], tuple[float, float, float]] = {}
for b, ts in {k[:2] for k in theo_seed}:
    for x, y in (("cg", "nes"), ("lb", "cg")):
        h = [math.log(theo_seed[b, ts, sd][x] / theo_seed[b, ts, sd][y]) for sd in SEEDS]
        m = tb(h)
        bien = T975[len(h) - 1] * math.sqrt(sum((v - m) ** 2 for v in h) / (len(h) - 1) / len(h))
        SC[x, y, b, ts] = (math.exp(m), math.exp(m - bien), math.exp(m + bien))
        g, lo, hi = (tp(v, 2) for v in SC[x, y, b, ts])
        dat(f"sc/{x}/{y}/{b}/{ts}", f"{g} [{lo}; {hi}]")
# Khoảng 95% của độ dốc số vòng theo kappa (số điểm - 2 bậc tự do)
for r in dpt:
    if r["dai_luong"] == "vong_lap_theo_kappa" and r["bai_toan"] == "bac_hai_trai_deu":
        a, h = TT[r["phuong_an"]], T975[int(r["so_diem"]) - 2] * float(r["sai_so_chuan_doc"])
        dat(f"dockc/{a}", f"[{tp(float(r['do_doc']) - h, 2)}; {tp(float(r['do_doc']) + h, 2)}]")

lam_tron = defaultdict(list)
for r in nghich:
    if r["nhom_tn"] == "cg_mat_truc_giao":
        lam_tron[r["nhan_tham_so"].split("=")[1]].append(float(r["sai_so_lam_tron"]))
for k, v in lam_tron.items():
    dat(f"lamtron/{k}", mu10(tb(v)))

# ---------- 6. Bảng số vòng và thời gian ----------
HANG = [
    ("trai", [("10", ""), ("50", ""), ("200", ""), ("1000", ""), ("3000", "")], "Bậc hai trải đều"),
    ("cum", [("10", ""), ("200", ""), ("3000", "")], "Bậc hai gom cụm"),
    ("ridge", [("1", "s=1"), ("15", "s=15"), ("40", "s=40")], "Ridge lệch thang"),
    ("log", [("1", r"\lambda=1"), ("0.1", r"\lambda=0{,}1"), ("0.01", r"\lambda=0{,}01")], r"Logistic $L_2$"),
]
dong = []
for i, (b, cac_ts, ten) in enumerate(HANG):
    if i:
        dong.append(r"\midrule")
    for j, (ts, nhan) in enumerate(cac_ts):
        o = [ten if j == 0 else "", f"${nhan}$" if nhan else "", lenh[f"kappa/{b}/{ts}"]]
        for a in THU_TU:
            k = (a, b, ts)
            if HT[k] < 1:
                o.append(rf"$>${nguyen(V[k])}")
            else:
                o.append(rf"{vong(V[k])}\,{{\tiny$\pm$\,{vong(BIEN[k]) if BIEN[k] < 100 else nguyen(BIEN[k])}}}")
        for a in THU_TU:
            s = ba_cs(T[a, b, ts])
            if HT[a, b, ts] < 1:
                s = f"$>${s}"
            o.append(rf"\textbf{{{s}}}" if NHANH.get((b, ts)) == a else s)
        dong.append(" & ".join(o) + r" \\")
dat("bang/vong_thoi_gian", "\n".join(dong))

RA.parent.mkdir(exist_ok=True)
with RA.open("w", encoding="utf-8", newline="\n") as f:
    f.write("% TỆP SINH TỰ ĐỘNG bởi scripts/tao_so_lieu_bao_cao.py từ results/. KHÔNG SỬA TAY.\n")
    for k in sorted(lenh):
        f.write(rf"\expandafter\def\csname sl@{k}\endcsname{{{lenh[k]}}}" + "\n")
print(f"Đã ghi {len(lenh)} số liệu vào {RA.relative_to(GOC)}")

# ---------- 7. Kiểm lại các nhận định viết bằng lời ----------
du = 0.8 * len(SEEDS)
kiem = [
    ("4, 5, 6", "Trải đều, n = 80, kappa <= 50: Nesterov nhanh hơn CG ở >= 4/5 hạt giống",
     all(CAP["nes", "cg", "trai", k] >= du for k in ("10", "50"))),
    ("4, 5, 6", "Trải đều, n = 80, kappa >= 1000: CG nhanh hơn Nesterov ở >= 4/5 hạt giống",
     all(CAP["cg", "nes", "trai", k] >= du for k in ("1000", "3000"))),
    ("4, 6, 8", "Trải đều, n = 80, kappa = 200: CG nhanh hơn Nesterov ở >= 4/5 hạt giống",
     CAP["cg", "nes", "trai", "200"] >= du),
    ("4, 6", "Trải đều, kappa = 100, n <= 200: Nesterov và CG chưa phân thắng bại (không bên nào >= 4/5)",
     all(max(CAP["nes", "cg", "ntrai", n], CAP["cg", "nes", "ntrai", n]) < du for n in ("100", "200"))),
    ("4, 6", "Trải đều, kappa = 100, n >= 400: CG nhanh hơn Nesterov ở >= 4/5 hạt giống",
     all(CAP["cg", "nes", "ntrai", n] >= du for n in ("400", "800"))),
    ("4, 5, 6", "Gom cụm và Ridge: CG nhanh nhất ở mọi mức",
     all(NHANH.get(k) == "cg" for k in [("cum", x) for x in ("10", "50", "200", "1000", "3000")]
         + [("ridge", x) for x in ("1", "5", "15", "40")])),
    ("3", "Sai số nghiệm không vượt cận kappa x phần dư ở mọi lượt chạy", vuot_can == 0),
    ("7", "Tỉ số CG/Nesterov: khoảng trên 1 khi kappa <= 50, dưới 1 khi kappa >= 200",
     all(SC["cg", "nes", "trai", k][1] > 1 for k in ("10", "50"))
     and all(SC["cg", "nes", "trai", k][2] < 1 for k in ("200", "1000", "3000"))),
    ("6, 7", "Tỉ số CG/Nesterov, kappa = 100: khoảng chứa 1 khi n = 400, dưới 1 khi n = 800",
     SC["cg", "nes", "ntrai", "400"][1] < 1 < SC["cg", "nes", "ntrai", "400"][2] and SC["cg", "nes", "ntrai", "800"][2] < 1),
    ("7", "Tỉ số L-BFGS/CG trên Logistic: khoảng dưới 1 ở mọi lambda",
     all(SC["lb", "cg", "log", x][2] < 1 for x in ("1", "0.1", "0.01"))),
    ("4, 5, 6, 8", "Logistic: L-BFGS nhanh nhất ở mọi lambda",
     all(NHANH.get(("log", x)) == "lb" for x in ("1", "0.1", "0.01"))),
    ("8 (D6)", "Trải đều, kappa = 10: GD nhanh hơn L-BFGS ở >= 4/5 hạt giống", CAP["gd", "lb", "trai", "10"] >= du),
    ("8 (D1)", "Trải đều, kappa = 3000: thời gian CG < Nesterov < L-BFGS < GD",
     T["cg", "trai", "3000"] < T["nes", "trai", "3000"] < T["lb", "trai", "3000"] < T["gd", "trai", "3000"]),
    ("4, 6", "n = 800: CG nhanh nhất ở cả hai họ", all(NHANH.get((b, "800")) == "cg" for b in ("ntrai", "nridge"))),
    ("4, 8", "Mọi độ dốc thời gian mỗi vòng theo n đều nhỏ hơn 2",
     all(v < 2 for k, v in D.items() if k[0] == "dtv")),
    ("4", "Độ dốc đoạn 400-800 lớn hơn độ dốc chung ở mọi thuật toán",
     all(DC[a, b] > D["dtv", a, b] for a, b in DC)),
    ("4", "Đoạn 400-800 trên Ridge: có thuật toán có độ dốc lớn hơn 2", any(DC[a, "ridge"] > 2 for a in THU_TU)),
    ("4", "Đoạn 400-800 trên bậc hai: GD, Nesterov trên 2; CG, L-BFGS dưới 2",
     min(DC["gd", "trai"], DC["nes", "trai"]) > 2 > max(DC["cg", "trai"], DC["lb", "trai"])),
    ("4", "n = 800: mỗi vòng L-BFGS đắt gấp 1,5 lần GD trở lên",
     all(tb(t_vong["lb", b, 800]) > 1.5 * tb(t_vong["gd", b, 800]) for b in ("trai", "ridge"))),
]
print("Kiểm nhận định trong báo cáo:")
for muc, cau, dung in kiem:
    print(f"  [{'ĐÚNG' if dung else 'SAI '}] Mục {muc}: {cau}")
if not all(d for *_, d in kiem):
    print("=> Có nhận định không còn đúng với số liệu mới. Sửa lời văn ở các mục trên.")
