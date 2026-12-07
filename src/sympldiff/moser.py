from typing import Tuple, List, Union, Dict
import numpy as np
import torch
from .operators import (
    SymplecticCurlDiffeo3D_NP,
    eval_sobolev_stream_2d_np,
    eval_sobolev_stream_2d_torch,
    eval_sobolev_stream_2d_pair_torch,
)

_MOSER_MASK_CACHE: Dict[Tuple[str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_moser_masks(device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), dtype)
    cached = _MOSER_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.no_grad():
        ma = torch.tensor([1.0, 0.0, 1.0, 0.0], device=device, dtype=dtype)
        mb = torch.tensor([0.0, 1.0, 0.0, 1.0], device=device, dtype=dtype)
    if len(_MOSER_MASK_CACHE) < 64:
        _MOSER_MASK_CACHE[key] = (ma, mb)
    return ma, mb


def _mobius_1d_forward_and_jac(
    u: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    coeffs_2d: np.ndarray,
    freqs: Tuple[int, ...] = (1, 2),
    bc_mode: str = "compact_dirichlet",
    max_g: float = 0.65,
    margin: float = 0.25
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c_a = np.zeros_like(coeffs_2d, dtype=np.float64)
    c_b = np.zeros_like(coeffs_2d, dtype=np.float64)
    c_a[:, :, 0] = coeffs_2d[:, :, 0]
    c_a[:, :, 2] = coeffs_2d[:, :, 2]
    c_b[:, :, 1] = coeffs_2d[:, :, 1]
    c_b[:, :, 3] = coeffs_2d[:, :, 3]

    ga_raw, dga_dv1, dga_dv2 = eval_sobolev_stream_2d_np(
        v1, v2, c_a, freqs=freqs, bc_mode=bc_mode, aniso_scale=np.pi, margin=margin
    )
    gb_raw, dgb_dv1, dgb_dv2 = eval_sobolev_stream_2d_np(
        v1, v2, c_b, freqs=freqs, bc_mode=bc_mode, aniso_scale=np.pi, margin=margin
    )

    sa = np.tanh(ga_raw / max_g)
    ga = max_g * sa
    dsa = 1.0 - sa ** 2
    a = np.tanh(ga)
    sech2_ga = 1.0 - a ** 2
    da_dv1 = sech2_ga * dsa * dga_dv1
    da_dv2 = sech2_ga * dsa * dga_dv2

    sb = np.tanh(gb_raw / max_g)
    gb = max_g * sb
    dsb = 1.0 - sb ** 2
    b = np.tanh(gb)
    sech2_gb = 1.0 - b ** 2
    db_dv1 = sech2_gb * dsb * dgb_dv1
    db_dv2 = sech2_gb * dsb * dgb_dv2

    u2 = u * u
    denom_b = 1.0 + b * u2
    inv_db = 1.0 / denom_b
    inv_db2 = inv_db * inv_db
    w = (1.0 + b) * u * inv_db
    dw_du = (1.0 + b) * (1.0 - b * u2) * inv_db2
    dw_db = u * (1.0 - u2) * inv_db2

    denom_a = 1.0 + a * w
    inv_da = 1.0 / denom_a
    inv_da2 = inv_da * inv_da
    u_new = (w + a) * inv_da
    du_dw = sech2_ga * inv_da2
    du_da = (1.0 - w * w) * inv_da2

    du_du = du_dw * dw_du
    du_dv1 = du_da * da_dv1 + (du_dw * dw_db) * db_dv1
    du_dv2 = du_da * da_dv2 + (du_dw * dw_db) * db_dv2

    return u_new, du_du, du_dv1, du_dv2, a


def _mobius_1d_inverse(
    u_new: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    coeffs_2d: np.ndarray,
    freqs: Tuple[int, ...] = (1, 2),
    bc_mode: str = "compact_dirichlet",
    max_g: float = 0.65,
    margin: float = 0.25
) -> np.ndarray:
    c_a = np.zeros_like(coeffs_2d, dtype=np.float64)
    c_b = np.zeros_like(coeffs_2d, dtype=np.float64)
    c_a[:, :, 0] = coeffs_2d[:, :, 0]
    c_a[:, :, 2] = coeffs_2d[:, :, 2]
    c_b[:, :, 1] = coeffs_2d[:, :, 1]
    c_b[:, :, 3] = coeffs_2d[:, :, 3]

    ga_raw, _, _ = eval_sobolev_stream_2d_np(
        v1, v2, c_a, freqs=freqs, bc_mode=bc_mode, aniso_scale=np.pi, margin=margin, need_grad=False
    )
    gb_raw, _, _ = eval_sobolev_stream_2d_np(
        v1, v2, c_b, freqs=freqs, bc_mode=bc_mode, aniso_scale=np.pi, margin=margin, need_grad=False
    )

    a = np.tanh(max_g * np.tanh(ga_raw / max_g))
    b = np.tanh(max_g * np.tanh(gb_raw / max_g))

    w = (u_new - a) / (1.0 - a * u_new)
    disc = np.maximum(0.0, (1.0 + b) ** 2 - 4.0 * b * (w * w))
    return (2.0 * w) / (1.0 + b + np.sqrt(disc))


class MoserCompressibleSymplecticDiffeo3D_NP:
    """Extension for compressible tissue deformation via Moser-Dacorogna coupling."""

    def __init__(
        self,
        freqs: Tuple[int, ...] = (1, 2),
        dt: float = 1.0,
        bc_mode: str = "compact_dirichlet",
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        strang_symmetric: bool = True,
        max_g: float = 0.65,
        margin: float = 0.25
    ):
        self.sdiff = SymplecticCurlDiffeo3D_NP(
            freqs=freqs, dt=dt, bc_mode=bc_mode, spacing=spacing,
            strang_symmetric=strang_symmetric, margin=margin
        )
        self.freqs = freqs
        self.bc_mode = bc_mode
        self.max_g = float(max_g)
        self.margin = float(margin)

    def forward_density_map(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray,
        density_coeffs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = X.astype(np.float64).copy()
        y = Y.astype(np.float64).copy()
        z = Z.astype(np.float64).copy()

        x1, dx1_dx, _, _, _ = _mobius_1d_forward_and_jac(
            x, y, z, density_coeffs[0], self.freqs, self.bc_mode, self.max_g, margin=self.margin
        )
        y1, dy1_dy, _, _, _ = _mobius_1d_forward_and_jac(
            y, x1, z, density_coeffs[1], self.freqs, self.bc_mode, self.max_g, margin=self.margin
        )
        z1, dz1_dz, _, _, _ = _mobius_1d_forward_and_jac(
            z, x1, y1, density_coeffs[2], self.freqs, self.bc_mode, self.max_g, margin=self.margin
        )

        exact_rho = dx1_dx * dy1_dy * dz1_dz
        return x1, y1, z1, exact_rho

    def inverse_density_map(
        self,
        X1: np.ndarray,
        Y1: np.ndarray,
        Z1: np.ndarray,
        density_coeffs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x1 = X1.astype(np.float64).copy()
        y1 = Y1.astype(np.float64).copy()
        z1 = Z1.astype(np.float64).copy()

        z = _mobius_1d_inverse(z1, x1, y1, density_coeffs[2], self.freqs, self.bc_mode, self.max_g, margin=self.margin)
        y = _mobius_1d_inverse(y1, x1, z, density_coeffs[1], self.freqs, self.bc_mode, self.max_g, margin=self.margin)
        x = _mobius_1d_inverse(x1, y, z, density_coeffs[0], self.freqs, self.bc_mode, self.max_g, margin=self.margin)
        return x, y, z

    def forward(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray,
        shear_coeffs_list: Union[np.ndarray, List[np.ndarray]],
        density_coeffs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x1, y1, z1, exact_rho = self.forward_density_map(X, Y, Z, density_coeffs)
        x_out, y_out, z_out = self.sdiff.forward(x1, y1, z1, shear_coeffs_list)
        return x_out, y_out, z_out, exact_rho

    def inverse(
        self,
        X_out: np.ndarray,
        Y_out: np.ndarray,
        Z_out: np.ndarray,
        shear_coeffs_list: Union[np.ndarray, List[np.ndarray]],
        density_coeffs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x1, y1, z1 = self.sdiff.inverse(X_out, Y_out, Z_out, shear_coeffs_list)
        return self.inverse_density_map(x1, y1, z1, density_coeffs)

    def exact_jacobian_determinant(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray,
        shear_coeffs_list: Union[np.ndarray, List[np.ndarray]],
        density_coeffs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        N = X.size
        x = X.ravel().astype(np.float64).copy()
        y = Y.ravel().astype(np.float64).copy()
        z = Z.ravel().astype(np.float64).copy()

        J = np.zeros((N, 3, 3), dtype=np.float64)
        J[:, 0, 0] = 1.0
        J[:, 1, 1] = 1.0
        J[:, 2, 2] = 1.0

        x1, dx1_dx, dx1_dy, dx1_dz, _ = _mobius_1d_forward_and_jac(
            x, y, z, density_coeffs[0], self.freqs, self.bc_mode, self.max_g, margin=self.margin
        )
        J_c1 = np.zeros_like(J)
        J_c1[:, 0, 0] = dx1_dx
        J_c1[:, 0, 1] = dx1_dy
        J_c1[:, 0, 2] = dx1_dz
        J_c1[:, 1, 1] = 1.0
        J_c1[:, 2, 2] = 1.0
        J = np.matmul(J_c1, J)

        y2, dy2_dy, dy2_dx1, dy2_dz, _ = _mobius_1d_forward_and_jac(
            y, x1, z, density_coeffs[1], self.freqs, self.bc_mode, self.max_g, margin=self.margin
        )
        J_c2 = np.zeros_like(J)
        J_c2[:, 0, 0] = 1.0
        J_c2[:, 1, 0] = dy2_dx1
        J_c2[:, 1, 1] = dy2_dy
        J_c2[:, 1, 2] = dy2_dz
        J_c2[:, 2, 2] = 1.0
        J = np.matmul(J_c2, J)

        z3, dz3_dz, dz3_dx1, dz3_dy2, _ = _mobius_1d_forward_and_jac(
            z, x1, y2, density_coeffs[2], self.freqs, self.bc_mode, self.max_g, margin=self.margin
        )
        J_c3 = np.zeros_like(J)
        J_c3[:, 0, 0] = 1.0
        J_c3[:, 1, 1] = 1.0
        J_c3[:, 2, 0] = dz3_dx1
        J_c3[:, 2, 1] = dz3_dy2
        J_c3[:, 2, 2] = dz3_dz
        J = np.matmul(J_c3, J)

        prescribed_rho = (dx1_dx * dy2_dy * dz3_dz).reshape(X.shape)
        det_d_rho = np.linalg.det(J).reshape(X.shape)
        return det_d_rho, prescribed_rho


def _mobius_ab_torch(
    v1: torch.Tensor,
    v2: torch.Tensor,
    coeffs_2d: torch.Tensor,
    freqs: Tuple[int, ...] = (1, 2),
    bc_mode: str = "compact_dirichlet",
    max_g: float = 0.65,
    margin: float = 0.25
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes bounded Mobius parameters (a, b) with |a|, |b| < tanh(max_g) < 1."""
    mask_a, mask_b = _get_moser_masks(coeffs_2d.device, v1.dtype)
    c_w = coeffs_2d.to(dtype=v1.dtype)

    ga_raw, gb_raw = eval_sobolev_stream_2d_pair_torch(
        v1, v2, c_w * mask_a, c_w * mask_b,
        freqs=freqs, bc_mode=bc_mode, aniso_scale=3.141592653589793, margin=margin
    )

    a = torch.tanh(max_g * torch.tanh(ga_raw / max_g))
    b = torch.tanh(max_g * torch.tanh(gb_raw / max_g))
    return a, b


def _mobius_1d_forward_torch(
    u: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    coeffs_2d: torch.Tensor,
    freqs: Tuple[int, ...] = (1, 2),
    bc_mode: str = "compact_dirichlet",
    max_g: float = 0.65,
    margin: float = 0.25
) -> torch.Tensor:
    """Strictly monotone 1D Mobius-Dacorogna coordinate warp on [-1, 1]."""
    a, b = _mobius_ab_torch(v1, v2, coeffs_2d, freqs=freqs, bc_mode=bc_mode, max_g=max_g, margin=margin)
    u2 = u * u
    w = ((1.0 + b) * u) / (1.0 + b * u2)
    u_new = (w + a) / (1.0 + a * w)
    return u_new


def _mobius_1d_inverse_torch(
    u_new: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    coeffs_2d: torch.Tensor,
    freqs: Tuple[int, ...] = (1, 2),
    bc_mode: str = "compact_dirichlet",
    max_g: float = 0.65,
    margin: float = 0.25
) -> torch.Tensor:
    """Closed-form analytical inverse of the 1D Mobius coordinate warp on [-1, 1]."""
    a, b = _mobius_ab_torch(v1, v2, coeffs_2d, freqs=freqs, bc_mode=bc_mode, max_g=max_g, margin=margin)
    u_clamped = torch.clamp(u_new, min=-1.0, max=1.0)
    denom_w = torch.clamp(1.0 - a * u_clamped, min=1e-5)
    w = torch.clamp((u_clamped - a) / denom_w, min=-1.0, max=1.0)
    disc = torch.clamp((1.0 + b) ** 2 - 4.0 * b * (w * w), min=1e-7)
    denom_root = torch.clamp(1.0 + b + torch.sqrt(disc), min=1e-5)
    return torch.clamp((2.0 * w) / denom_root, min=-1.0, max=1.0)


def moser_density_forward_torch(
    X: torch.Tensor,
    Y: torch.Tensor,
    Z: torch.Tensor,
    density_coeffs: torch.Tensor,
    freqs: Tuple[int, ...] = (1, 2),
    bc_mode: str = "compact_dirichlet",
    max_g: float = 0.65,
    margin: float = 0.25
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable 3D triangular Mobius density diffeomorphism (det(J) > 0 everywhere).

    Supports density_coeffs of shape (B, 3, F, F, 4) or (3, F, F, 4).
    """
    unbatched = (density_coeffs.ndim == 4)
    if unbatched:
        x = X.unsqueeze(0)
        y = Y.unsqueeze(0)
        z = Z.unsqueeze(0)
        dc = density_coeffs.unsqueeze(0)
    else:
        x, y, z, dc = X, Y, Z, density_coeffs

    x1 = _mobius_1d_forward_torch(x, y, z, dc[:, 0], freqs=freqs, bc_mode=bc_mode, max_g=max_g, margin=margin)
    y1 = _mobius_1d_forward_torch(y, x1, z, dc[:, 1], freqs=freqs, bc_mode=bc_mode, max_g=max_g, margin=margin)
    z1 = _mobius_1d_forward_torch(z, x1, y1, dc[:, 2], freqs=freqs, bc_mode=bc_mode, max_g=max_g, margin=margin)

    if unbatched:
        return x1.squeeze(0), y1.squeeze(0), z1.squeeze(0)
    return x1, y1, z1


def moser_density_inverse_torch(
    X1: torch.Tensor,
    Y1: torch.Tensor,
    Z1: torch.Tensor,
    density_coeffs: torch.Tensor,
    freqs: Tuple[int, ...] = (1, 2),
    bc_mode: str = "compact_dirichlet",
    max_g: float = 0.65,
    margin: float = 0.25
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact closed-form analytical inverse of the 3D Mobius density diffeomorphism."""
    unbatched = (density_coeffs.ndim == 4)
    if unbatched:
        x1 = X1.unsqueeze(0)
        y1 = Y1.unsqueeze(0)
        z1 = Z1.unsqueeze(0)
        dc = density_coeffs.unsqueeze(0)
    else:
        x1, y1, z1, dc = X1, Y1, Z1, density_coeffs

    z = _mobius_1d_inverse_torch(z1, x1, y1, dc[:, 2], freqs=freqs, bc_mode=bc_mode, max_g=max_g, margin=margin)
    y = _mobius_1d_inverse_torch(y1, x1, z, dc[:, 1], freqs=freqs, bc_mode=bc_mode, max_g=max_g, margin=margin)
    x = _mobius_1d_inverse_torch(x1, y, z, dc[:, 0], freqs=freqs, bc_mode=bc_mode, max_g=max_g, margin=margin)

    if unbatched:
        return x.squeeze(0), y.squeeze(0), z.squeeze(0)
    return x, y, z
