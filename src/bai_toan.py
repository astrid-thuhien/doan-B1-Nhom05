from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import expit


# [C02] Khuôn dữ liệu chung cho cả 3 họ bài toán (Bậc hai, Ridge, Logistic L2)
@dataclass
class BaiToan:
    """Đối tượng bài toán thống nhất để cả 4 thuật toán gọi chung giao diện."""

    ten: str
    kich_co: int
    f: Callable[[np.ndarray], float]
    grad: Callable[[np.ndarray], np.ndarray]
    x0: np.ndarray
    x_star: np.ndarray
    L: float
    mu: float
    kappa: float
    bo_nho_bai_toan_byte: int
    matvec: Callable[[np.ndarray], np.ndarray] | None = None
    A: np.ndarray | None = None
    b: np.ndarray | None = None
    x_solve: np.ndarray | None = None
    ghi_chu_them: str = ""


def _sinh_ma_tran_truc_giao(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sinh ma trận trực giao Q ngẫu nhiên (phân phối Haar) qua phân rã QR."""
    M = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(M)
    dau = np.sign(np.diag(R))
    dau[dau == 0.0] = 1.0
    return Q * dau


def _dong_goi_bac_hai(
    ten: str,
    eigvals: np.ndarray,
    seed: int,
    xoay_truc: bool = True,
    ghi_chu_them: str = "",
) -> BaiToan:
    rng = np.random.default_rng(seed)
    n = int(eigvals.size)
    mu = float(np.min(eigvals))
    L = float(np.max(eigvals))
    kappa = L / mu

    # Sinh x_star và x0 trước để cùng seed thì bản xoay trục và đường chéo dùng chung
    x_star = rng.standard_normal(n)
    x0 = rng.standard_normal(n)

    if xoay_truc:
        Q = _sinh_ma_tran_truc_giao(n, rng)
        A = (Q * eigvals) @ Q.T
        A = 0.5 * (A + A.T)
        b = A @ x_star

        # [C08] Nghiệm giải trực tiếp để tách sai số làm tròn khỏi sai số dừng/tối ưu
        try:
            x_solve = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            x_solve = np.full(n, np.nan, dtype=np.float64)

        bo_nho_bt = int(A.nbytes + b.nbytes)

        def matvec(v: np.ndarray) -> np.ndarray:
            return A @ v

        def ham_f(x: np.ndarray) -> float:
            return float(0.5 * (x @ (A @ x)) - b @ x)

        def ham_grad(x: np.ndarray) -> np.ndarray:
            return A @ x - b

        return BaiToan(
            ten=ten,
            kich_co=n,
            f=ham_f,
            grad=ham_grad,
            x0=x0,
            x_star=x_star,
            L=L,
            mu=mu,
            kappa=kappa,
            bo_nho_bai_toan_byte=bo_nho_bt,
            matvec=matvec,
            A=A,
            b=b,
            x_solve=x_solve,
            ghi_chu_them=ghi_chu_them,
        )

    b = eigvals * x_star
    x_solve = b / eigvals
    bo_nho_bt = int(eigvals.nbytes + b.nbytes)

    def matvec_diag(v: np.ndarray) -> np.ndarray:
        return eigvals * v

    def ham_f_diag(x: np.ndarray) -> float:
        return float(0.5 * (x @ (eigvals * x)) - b @ x)

    def ham_grad_diag(x: np.ndarray) -> np.ndarray:
        return eigvals * x - b

    return BaiToan(
        ten=ten,
        kich_co=n,
        f=ham_f_diag,
        grad=ham_grad_diag,
        x0=x0,
        x_star=x_star,
        L=L,
        mu=mu,
        kappa=kappa,
        bo_nho_bai_toan_byte=bo_nho_bt,
        matvec=matvec_diag,
        A=None,
        b=b,
        x_solve=x_solve,
        ghi_chu_them=ghi_chu_them,
    )


# [C03] Hàm bậc hai SPD phổ trải đều theo thang log trong [1, kappa]
def tao_bac_hai_trai_deu(
    n: int,
    kappa: float,
    seed: int,
    xoay_truc: bool = True,
) -> BaiToan:
    """Hàm bậc hai SPD với phổ trị riêng trải đều theo thang log trong [1, kappa]."""
    if n < 1:
        raise ValueError("n phải >= 1")
    if kappa < 1.0:
        raise ValueError("kappa phải >= 1.0")
    eigvals = (
        np.array([1.0], dtype=np.float64)
        if n == 1
        else np.geomspace(1.0, float(kappa), n)
    )
    ten = "bac_hai_trai_deu" if xoay_truc else "bac_hai_duong_cheo"
    return _dong_goi_bac_hai(
        ten=ten,
        eigvals=eigvals,
        seed=seed,
        xoay_truc=xoay_truc,
        ghi_chu_them=f"xoay_truc={xoay_truc}",
    )


# [C04] Hàm bậc hai SPD phổ gom cụm quanh 1 (chỉ vài trị riêng lớn tới kappa)
def tao_bac_hai_gom_cum(
    n: int,
    kappa: float,
    seed: int,
    so_tri_rieng_lon: int = 5,
    do_nhieu_cum: float = 0.05,
) -> BaiToan:
    """Hàm bậc hai SPD có kappa lớn nhưng đa số trị riêng gom quanh 1."""
    if n < 2:
        raise ValueError("n phải >= 2 cho bài toán phổ gom cụm")
    if kappa < 1.0:
        raise ValueError("kappa phải >= 1.0")
    if do_nhieu_cum < 0.0:
        raise ValueError("do_nhieu_cum phải >= 0.0")

    rng_cum = np.random.default_rng(seed + 10_000)
    k_lon = max(1, min(int(so_tri_rieng_lon), n - 1))
    k_cum = n - k_lon

    nhieu_thuc = min(float(do_nhieu_cum), max(0.0, float(kappa) - 1.0))
    cum = 1.0 + rng_cum.uniform(0.0, nhieu_thuc, size=k_cum)
    cum[0] = 1.0
    if k_lon == 1:
        lon = np.array([float(kappa)], dtype=np.float64)
    else:
        bat_dau = min(10.0, float(kappa))
        lon = np.geomspace(bat_dau, float(kappa), k_lon)
        lon[-1] = float(kappa)

    eigvals = np.concatenate([cum, lon])
    return _dong_goi_bac_hai(
        ten="bac_hai_gom_cum",
        eigvals=eigvals,
        seed=seed,
        xoay_truc=True,
        ghi_chu_them=f"so_tri_rieng_lon={k_lon};do_nhieu_cum={nhieu_thuc}",
    )


# [C05, C06, C07] Hồi quy Ridge lệch thang + đối chứng SVD + nghiệm phương trình chuẩn
def tao_ridge_lech_thang(
    n: int,
    seed: int,
    m_ratio: float = 2.0,
    lam: float = 1.0,
    rho: float = 0.9,
    do_lech_thang: float = 15.0,
    nhieu_std: float = 0.1,
) -> BaiToan:
    """Hồi quy Ridge f(w) = 1/(2m)||Xw - y||_2^2 + lam/2||w||_2^2 có tương quan và lệch thang."""
    if n < 1:
        raise ValueError("n phải >= 1")
    if m_ratio <= 0.0:
        raise ValueError("m_ratio phải > 0")
    if lam <= 0.0:
        raise ValueError("lam phải > 0 để đảm bảo xác định dương")
    if not (0.0 <= rho < 1.0):
        raise ValueError("rho phải nằm trong [0, 1)")
    if do_lech_thang < 1.0:
        raise ValueError("do_lech_thang phải >= 1.0")
    if nhieu_std < 0.0:
        raise ValueError("nhieu_std phải >= 0.0")

    rng = np.random.default_rng(seed)
    m = max(int(round(m_ratio * n)), 2)

    u = rng.standard_normal((m, 1))
    Z = rng.standard_normal((m, n))
    X0 = np.sqrt(rho) * u + np.sqrt(1.0 - rho) * Z
    scales = np.geomspace(1.0, float(do_lech_thang), n)
    X = X0 * scales

    # w_true chỉ dùng sinh dữ liệu y; nghiệm tối ưu đối chứng là w_svd
    w_true = rng.standard_normal(n) / scales
    y = X @ w_true + nhieu_std * rng.standard_normal(m)
    x0 = np.zeros(n, dtype=np.float64)

    # [C06] Đối chứng SVD qua hệ mở rộng (không lập X^T X -> không bình phương cond(X))
    inv_sqrt_m = 1.0 / np.sqrt(m)
    X_aug = np.vstack([inv_sqrt_m * X, np.sqrt(lam) * np.eye(n, dtype=np.float64)])
    y_aug = np.concatenate([inv_sqrt_m * y, np.zeros(n, dtype=np.float64)])
    w_svd, *_ = np.linalg.lstsq(X_aug, y_aug, rcond=None)

    # [C07] Nghiệm phương trình chuẩn (CHỈ dùng cho thí nghiệm tách nguồn sai số)
    rhs = (X.T @ y) / m
    H_normal = (X.T @ X) / m + lam * np.eye(n, dtype=np.float64)
    try:
        w_normal = np.linalg.solve(H_normal, rhs)
    except np.linalg.LinAlgError:
        w_normal = np.full(n, np.nan, dtype=np.float64)

    # L, mu, kappa thực của Hessian tính từ giá trị kỳ dị của X / sqrt(m)
    svals = np.linalg.svd(inv_sqrt_m * X, compute_uv=False)
    L = float(svals[0] ** 2 + lam)
    mu = float((svals[-1] ** 2 if m >= n else 0.0) + lam)
    kappa = L / mu
    cond_X = float(svals[0] / svals[-1]) if (m >= n and svals[-1] > 0.0) else float("inf")

    # Tách phép nhân để không vô tình lập tường minh X^T X trong GD / CG
    def matvec(v: np.ndarray) -> np.ndarray:
        return (X.T @ (X @ v)) / m + lam * v

    def ham_f(w: np.ndarray) -> float:
        r = X @ w - y
        return float(0.5 * (r @ r) / m + 0.5 * lam * (w @ w))

    def ham_grad(w: np.ndarray) -> np.ndarray:
        return (X.T @ (X @ w - y)) / m + lam * w

    return BaiToan(
        ten="ridge_lech_thang",
        kich_co=n,
        f=ham_f,
        grad=ham_grad,
        x0=x0,
        x_star=w_svd,
        L=L,
        mu=mu,
        kappa=kappa,
        bo_nho_bai_toan_byte=int(X.nbytes + y.nbytes),
        matvec=matvec,
        A=None,
        b=rhs,
        x_solve=w_normal,
        ghi_chu_them=f"m={m};rho={rho};lech_thang={do_lech_thang};lam={lam};cond_X={cond_X:.4g}",
    )


def tao_bac_hai_tuy_chinh(
    A: np.ndarray,
    b: np.ndarray,
    x0: np.ndarray | None = None,
    ten: str = "bai_toan_nho",
) -> BaiToan:
    """Tạo bài toán bậc hai SPD nhỏ từ (A, b) để kiểm thử tính tay trong pytest."""
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A phải là ma trận vuông")
    if b.ndim != 1 or b.size != A.shape[0]:
        raise ValueError("b phải là vectơ 1 chiều có cùng kích cỡ với A")
    if not np.allclose(A, A.T, rtol=1e-10, atol=1e-12):
        raise ValueError("A phải đối xứng")

    A_sym = 0.5 * (A + A.T)
    eigvals = np.linalg.eigvalsh(A_sym)
    mu = float(eigvals[0])
    L = float(eigvals[-1])
    if mu <= 0.0:
        raise ValueError("A phải xác định dương (mọi trị riêng > 0)")

    n = int(b.size)
    x_init = np.zeros(n, dtype=np.float64) if x0 is None else np.array(x0, dtype=np.float64, copy=True)
    if x_init.shape != (n,):
        raise ValueError("x0 phải có shape (n,)")
    x_star = np.linalg.solve(A_sym, b)

    return BaiToan(
        ten=ten,
        kich_co=n,
        f=lambda x: float(0.5 * (x @ (A_sym @ x)) - b @ x),
        grad=lambda x: A_sym @ x - b,
        x0=x_init,
        x_star=x_star,
        L=L,
        mu=mu,
        kappa=L / mu,
        bo_nho_bai_toan_byte=int(A_sym.nbytes + b.nbytes),
        matvec=lambda v: A_sym @ v,
        A=A_sym,
        b=b,
        x_solve=x_star.copy(),
    )


# --- PHẦN CỦA NGUYỄN THỊ THU HIỀN (24110016) ---


def _newton_logistic(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    tol: float,
    max_iter: int = 100,
) -> tuple[np.ndarray, int, float]:
    """Nghiệm đối chứng của Logistic L2 bằng Newton có lùi bước, toàn bộ ở float64.

    Mỗi bước giải H(w) p = -g(w), rồi giảm t = 1, 1/2, 1/4, ... tới khi ||g|| giảm đủ.
    Trả về (w, số bước Newton, ||g(w)||_2 / ||g(0)||_2).
    """
    m, n = X.shape
    I = np.eye(n, dtype=np.float64)

    def tinh_grad(w: np.ndarray) -> np.ndarray:
        return X.T @ (expit(X @ w) - y) / m + lam * w

    w = np.zeros(n, dtype=np.float64)
    g = tinh_grad(w)
    g0_norm = float(np.linalg.norm(g))
    if g0_norm == 0.0:
        return w, 0, 0.0
    g_norm = g0_norm

    so_buoc = 0
    while so_buoc < max_iter and g_norm > tol * g0_norm:
        p = expit(X @ w)
        d = p * (1.0 - p)
        H = (X.T * d) @ X / m + lam * I
        huong = np.linalg.solve(H, -g)

        t = 1.0
        da_giam = False
        while t > 1e-10:
            w_moi = w + t * huong
            g_moi = tinh_grad(w_moi)
            g_moi_norm = float(np.linalg.norm(g_moi))
            if g_moi_norm <= (1.0 - 1e-4 * t) * g_norm:
                da_giam = True
                break
            t *= 0.5
        if not da_giam:
            break  # ||g|| đã chạm sàn làm tròn, không giảm thêm được

        w, g, g_norm = w_moi, g_moi, g_moi_norm
        so_buoc += 1

    ti_le = g_norm / g0_norm
    if ti_le > max(tol, 1e-10):
        raise RuntimeError(f"Newton chưa đủ chính xác để làm đối chứng: ||g||/||g0|| = {ti_le:.2e}")
    return w, so_buoc, ti_le


def tao_logistic_l2(
    n: int,
    seed: int,
    m_ratio: float = 2.0,
    lam: float = 0.1,
    rho: float = 0.9,
    do_lech_thang: float = 10.0,
    newton_tol: float = 1e-12,
) -> BaiToan:
    """Hồi quy Logistic có phạt L2, nhãn y thuộc {0, 1}.

    f(w) = 1/m * sum_i [log(1 + exp(x_i^T w)) - y_i x_i^T w] + lam/2 ||w||_2^2
    Dữ liệu X có tương quan (rho) và lệch thang (do_lech_thang) giống bài Ridge.
    """
    if n < 1:
        raise ValueError("n phải >= 1")
    if m_ratio <= 0.0:
        raise ValueError("m_ratio phải > 0")
    if lam <= 0.0:
        raise ValueError("lam phải > 0 để hàm lồi mạnh")
    if not (0.0 <= rho < 1.0):
        raise ValueError("rho phải nằm trong [0, 1)")
    if do_lech_thang < 1.0:
        raise ValueError("do_lech_thang phải >= 1.0")
    if newton_tol <= 0.0:
        raise ValueError("newton_tol phải > 0")

    rng = np.random.default_rng(seed)
    m = max(int(round(m_ratio * n)), 2)

    u = rng.standard_normal((m, 1))
    Z = rng.standard_normal((m, n))
    scales = np.geomspace(1.0, float(do_lech_thang), n)
    X = (np.sqrt(rho) * u + np.sqrt(1.0 - rho) * Z) * scales

    # w_that chỉ dùng để sinh nhãn; nghiệm đối chứng là w_newton.
    # Chia sqrt(n) để x_i^T w_that không lớn dần theo n (nhãn vẫn có nhiễu).
    w_that = rng.standard_normal(n) / (scales * np.sqrt(n))
    y = (rng.random(m) < expit(X @ w_that)).astype(np.float64)

    w_newton, so_buoc_newton, grad_newton = _newton_logistic(X, y, lam, newton_tol)

    # Hessian: H(w) = X^T D X / m + lam I, D = diag(p(1-p)), 0 < p(1-p) <= 1/4.
    # Suy ra lam I <= H(w) <= (sigma_max(X)^2 / (4m) + lam) I với mọi w.
    sigma_max = float(np.linalg.norm(X, 2))
    L = 0.25 * sigma_max**2 / m + lam
    mu = float(lam)

    # Số điều kiện của Hessian ngay tại nghiệm, ghi thêm để đối chiếu với cận L/mu
    p_sao = expit(X @ w_newton)
    H_sao = (X.T * (p_sao * (1.0 - p_sao))) @ X / m + lam * np.eye(n, dtype=np.float64)
    tri_rieng = np.linalg.eigvalsh(H_sao)
    kappa_tai_nghiem = float(tri_rieng[-1] / tri_rieng[0])

    def ham_f(w: np.ndarray) -> float:
        z = X @ w
        # logaddexp(0, z) = log(1 + e^z) nhưng không tràn số khi z lớn
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * (w @ w))

    def ham_grad(w: np.ndarray) -> np.ndarray:
        return X.T @ (expit(X @ w) - y) / m + lam * w

    return BaiToan(
        ten="logistic_l2",
        kich_co=n,
        f=ham_f,
        grad=ham_grad,
        x0=np.zeros(n, dtype=np.float64),
        x_star=w_newton,
        L=L,
        mu=mu,
        kappa=L / mu,
        bo_nho_bai_toan_byte=int(X.nbytes + y.nbytes),
        matvec=None,  # Hessian phụ thuộc w nên CG tự chuyển sang bản phi tuyến
        ghi_chu_them=(
            f"m={m};rho={rho};lech_thang={do_lech_thang};lam={lam};"
            f"kappa_tai_nghiem={kappa_tai_nghiem:.4g};"
            f"newton_buoc={so_buoc_newton};newton_grad={grad_newton:.1e}"
        ),
    )


if __name__ == "__main__":
    danh_sach = [
        tao_bac_hai_trai_deu(n=80, kappa=1000.0, seed=0),
        tao_bac_hai_trai_deu(n=80, kappa=1000.0, seed=0, xoay_truc=False),
        tao_bac_hai_gom_cum(n=80, kappa=1000.0, seed=0),
        tao_ridge_lech_thang(n=80, seed=0),
    ]
    for bt in danh_sach:
        lech = float(np.linalg.norm(bt.x_solve - bt.x_star) / np.linalg.norm(bt.x_star))
        print(
            f"{bt.ten:19s} | n={bt.kich_co:2d} | mu={bt.mu:.4f} | "
            f"L={bt.L:8.2f} | kappa={bt.kappa:8.2f} | "
            f"mem={bt.bo_nho_bai_toan_byte:6d} B | lech_solve={lech:.2e}"
        )
