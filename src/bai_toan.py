from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class BaiToan:
    ten: str
    kich_co: int
    kappa: float
    mu: float
    L: float
    x_dung: np.ndarray
    x_doi_chung_solve: np.ndarray
    rhs: np.ndarray
    bo_nho_bai_toan_byte: int
    ham_matvec: Callable[[np.ndarray], np.ndarray]
    ham_gia_tri: Callable[[np.ndarray], float]
    ham_gradient: Callable[[np.ndarray], np.ndarray]
    ghi_chu_them: str = ""

    def matvec(self, v: np.ndarray) -> np.ndarray:
        return self.ham_matvec(v)

    def gia_tri(self, x: np.ndarray) -> float:
        return self.ham_gia_tri(x)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return self.ham_gradient(x)


def _sinh_ma_tran_truc_giao(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sinh ma trận trực giao Q ngẫu nhiên (phân phối Haar) từ QR."""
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

    x_true = rng.standard_normal(n)

    if xoay_truc:
        Q = _sinh_ma_tran_truc_giao(n, rng)
        # (Q * eigvals) @ Q.T tránh cấp phát thêm ma trận đường chéo n x n
        A = (Q * eigvals) @ Q.T
        A = 0.5 * (A + A.T)
        b = A @ x_true
        x_solve = np.linalg.solve(A, b)
        bo_nho_bt = int(A.nbytes + b.nbytes)

        def matvec(v: np.ndarray) -> np.ndarray:
            return A @ v

        def gia_tri(x: np.ndarray) -> float:
            return float(0.5 * (x @ (A @ x)) - b @ x)

        def gradient(x: np.ndarray) -> np.ndarray:
            return A @ x - b
    else:
        b = eigvals * x_true
        x_solve = b / eigvals
        bo_nho_bt = int(eigvals.nbytes + b.nbytes)

        def matvec(v: np.ndarray) -> np.ndarray:
            return eigvals * v

        def gia_tri(x: np.ndarray) -> float:
            return float(0.5 * (x @ (eigvals * x)) - b @ x)

        def gradient(x: np.ndarray) -> np.ndarray:
            return eigvals * x - b

    return BaiToan(
        ten=ten,
        kich_co=n,
        kappa=kappa,
        mu=mu,
        L=L,
        x_dung=x_true,
        x_doi_chung_solve=x_solve,
        rhs=b,
        bo_nho_bai_toan_byte=bo_nho_bt,
        ham_matvec=matvec,
        ham_gia_tri=gia_tri,
        ham_gradient=gradient,
        ghi_chu_them=ghi_chu_them,
    )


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
    eigvals = np.array([1.0], dtype=np.float64) if n == 1 else np.geomspace(1.0, float(kappa), n)
    ten = "bac_hai_trai_deu" if xoay_truc else "bac_hai_duong_cheo"
    return _dong_goi_bac_hai(
        ten=ten,
        eigvals=eigvals,
        seed=seed,
        xoay_truc=xoay_truc,
        ghi_chu_them=f"xoay_truc={xoay_truc}",
    )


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
    rng_cum = np.random.default_rng(seed + 10_000)
    k_lon = max(1, min(int(so_tri_rieng_lon), n - 1))
    k_cum = n - k_lon

    cum = 1.0 + rng_cum.uniform(0.0, do_nhieu_cum, size=k_cum)
    cum[0] = 1.0  # đảm bảo mu chính xác bằng 1.0
    if k_lon == 1:
        lon = np.array([float(kappa)], dtype=np.float64)
    else:
        bat_dau = min(10.0, float(kappa))
        lon = np.geomspace(bat_dau, float(kappa), k_lon)
        lon[-1] = float(kappa)  # đảm bảo L chính xác bằng kappa

    eigvals = np.concatenate([cum, lon])
    return _dong_goi_bac_hai(
        ten="bac_hai_gom_cum",
        eigvals=eigvals,
        seed=seed,
        xoay_truc=True,
        ghi_chu_them=f"so_tri_rieng_lon={k_lon}",
    )


def tao_ridge_lech_thang(
    n: int,
    seed: int,
    m_ratio: float = 2.0,
    lam: float = 1.0,
    rho: float = 0.9,
    do_lech_thang: float = 15.0,
    nhieu_std: float = 0.1,
) -> BaiToan:
    """Hồi quy Ridge f(w) = 1/(2m)||Xw - y||^2 + lam/2||w||^2 có tương quan và lệch thang."""
    if not (0.0 <= rho < 1.0):
        raise ValueError("rho phải nằm trong [0, 1)")
    if lam <= 0.0:
        raise ValueError("lam phải > 0 để đảm bảo xác định dương")

    rng = np.random.default_rng(seed)
    m = max(int(round(m_ratio * n)), 2)

    # Tạo ma trận đặc trưng tương quan mạnh và lệch thang đo
    u = rng.standard_normal((m, 1))
    Z = rng.standard_normal((m, n))
    X0 = np.sqrt(rho) * u + np.sqrt(1.0 - rho) * Z
    scales = np.geomspace(1.0, float(do_lech_thang), n)
    X = X0 * scales

    # Chia theo scales để mọi cột đều đóng góp có ý nghĩa vào y
    w_true = rng.standard_normal(n) / scales
    y = X @ w_true + nhieu_std * rng.standard_normal(m)

    # Đáp số đối chứng bằng SVD trên hệ mở rộng (không bình phương kappa của X)
    inv_sqrt_m = 1.0 / np.sqrt(m)
    X_aug = np.vstack([inv_sqrt_m * X, np.sqrt(lam) * np.eye(n)])
    y_aug = np.concatenate([inv_sqrt_m * y, np.zeros(n)])
    w_star, *_ = np.linalg.lstsq(X_aug, y_aug, rcond=None)

    # Nghiệm qua phương trình chuẩn để đo sai số làm tròn khi bình phương kappa(X)
    rhs = (X.T @ y) / m
    H = (X.T @ X) / m + lam * np.eye(n)
    w_solve = np.linalg.solve(H, rhs)

    # Trị riêng chính xác của Hessian từ giá trị kỳ dị của X / sqrt(m)
    svals = np.linalg.svd(inv_sqrt_m * X, compute_uv=False)
    L = float(svals[0] ** 2 + lam)
    mu = float((svals[-1] ** 2 if m >= n else 0.0) + lam)
    kappa = L / mu

    def matvec(v: np.ndarray) -> np.ndarray:
        return (X.T @ (X @ v)) / m + lam * v

    def gia_tri(w: np.ndarray) -> float:
        r = X @ w - y
        return float(0.5 * (r @ r) / m + 0.5 * lam * (w @ w))

    def gradient(w: np.ndarray) -> np.ndarray:
        return (X.T @ (X @ w - y)) / m + lam * w

    return BaiToan(
        ten="ridge_lech_thang",
        kich_co=n,
        kappa=kappa,
        mu=mu,
        L=L,
        x_dung=w_star,
        x_doi_chung_solve=w_solve,
        rhs=rhs,
        bo_nho_bai_toan_byte=int(X.nbytes + y.nbytes),
        ham_matvec=matvec,
        ham_gia_tri=gia_tri,
        ham_gradient=gradient,
        ghi_chu_them=f"m={m};rho={rho};lech_thang={do_lech_thang};lam={lam}",
    )


def tao_bac_hai_tuy_chinh(
    A: np.ndarray,
    b: np.ndarray,
    ten: str = "bai_toan_nho",
) -> BaiToan:
    """Khởi tạo bài toán bậc hai nhỏ từ ma trận A, vectơ b (dùng cho unit test)."""
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    eigvals = np.linalg.eigvalsh(A)
    mu = float(eigvals[0])
    L = float(eigvals[-1])
    x_star = np.linalg.solve(A, b)

    return BaiToan(
        ten=ten,
        kich_co=int(b.size),
        kappa=L / mu,
        mu=mu,
        L=L,
        x_dung=x_star,
        x_doi_chung_solve=x_star.copy(),
        rhs=b,
        bo_nho_bai_toan_byte=int(A.nbytes + b.nbytes),
        ham_matvec=lambda v: A @ v,
        ham_gia_tri=lambda x: float(0.5 * (x @ (A @ x)) - b @ x),
        ham_gradient=lambda x: A @ x - b,
    )