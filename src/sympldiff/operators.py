from typing import Tuple, List, Union, Optional, Dict
import math
import numpy as np
import torch
from .boundary import boundary_envelope_np, boundary_envelope_torch


_DEFAULT_SOBOLEV_CHUNK_SIZE = 262144
_SOBOLEV_CACHE: Dict[Tuple[Tuple[int, ...], float, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_sobolev_constants(
    freqs: Tuple[int, ...],
    aniso_scale: float,
    device: torch.device,
    dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns cached (freqs_pi, scale_mat) on target device/dtype with zero CPU->GPU transfer overhead."""
    f_tuple = tuple(int(f) for f in freqs)
    sc_val = float(aniso_scale)
    key = (f_tuple, sc_val, str(device), dtype)
    cached = _SOBOLEV_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.no_grad():
        f_arr = torch.tensor(f_tuple, device=device, dtype=dtype)
        fx_g, fy_g = torch.meshgrid(f_arr, f_arr, indexing="ij")
        scale_mat = (sc_val / (math.pi * torch.sqrt(fx_g * fx_g + fy_g * fy_g))).view(1, len(f_tuple), len(f_tuple), 1)
        freqs_pi = (f_arr * math.pi).view(1, 1, len(f_tuple))
    if len(_SOBOLEV_CACHE) < 512:
        _SOBOLEV_CACHE[key] = (freqs_pi, scale_mat)
    return freqs_pi, scale_mat


def _bc_mode_to_code(bc_mode: str) -> int:
    if bc_mode == "dirichlet":
        return 0
    if bc_mode == "compact_dirichlet":
        return 1
    return 2


def _build_W_matrix(c_b: torch.Tensor, scale_mat: torch.Tensor) -> torch.Tensor:
    """Builds bilinear matrix W of shape (..., 2F, 2F) from (..., F, F, 4)."""
    cs = c_b * scale_mat
    c0 = cs[..., 0]  # su * sv
    c1 = cs[..., 1]  # cu * cv
    c2 = cs[..., 2]  # su * cv
    c3 = cs[..., 3]  # cu * sv
    return torch.cat([torch.cat([c0, c2], dim=-1), torch.cat([c3, c1], dim=-1)], dim=-2)


@torch.jit.script
def _jit_boundary_envelope(u: torch.Tensor, v: torch.Tensor, bc_code: int, margin: float) -> torch.Tensor:
    if bc_code == 0:
        uc = torch.clamp(u, -1.0, 1.0)
        vc = torch.clamp(v, -1.0, 1.0)
        return (torch.cos(1.5707963267948966 * uc) ** 2) * (torch.cos(1.5707963267948966 * vc) ** 2)
    elif bc_code == 1:
        L = 1.0 - margin
        us = torch.clamp(u / L, -1.0, 1.0)
        vs = torch.clamp(v / L, -1.0, 1.0)
        return (torch.cos(1.5707963267948966 * us) ** 2) * (torch.cos(1.5707963267948966 * vs) ** 2)
    return torch.ones_like(u)


@torch.jit.script
def _jit_boundary_envelope_with_grad(
    u: torch.Tensor,
    v: torch.Tensor,
    bc_code: int,
    margin: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if bc_code == 2:
        ones = torch.ones_like(u)
        zeros = torch.zeros_like(u)
        return ones, zeros, zeros
    L = 1.0 if bc_code == 0 else (1.0 - margin)
    us = torch.clamp(u / L, -1.0, 1.0)
    vs = torch.clamp(v / L, -1.0, 1.0)
    half_pi = 1.5707963267948966
    pi_val = 3.141592653589793
    wu = torch.cos(half_pi * us)
    wu = wu * wu
    wv = torch.cos(half_pi * vs)
    wv = wv * wv
    factor = -0.5 * pi_val / L
    du_wu = factor * torch.sin(pi_val * us) * ((u >= -L) & (u <= L)).to(u.dtype)
    dv_wv = factor * torch.sin(pi_val * vs) * ((v >= -L) & (v <= L)).to(v.dtype)
    return wu * wv, du_wu * wv, wu * dv_wv


@torch.jit.script
def _jit_eval_sobolev_chunk(
    u_c: torch.Tensor,
    v_c: torch.Tensor,
    W: torch.Tensor,
    freqs_pi: torch.Tensor,
    bc_code: int,
    margin: float
) -> torch.Tensor:
    B = u_c.shape[0]
    uv = torch.cat([u_c, v_c], dim=0)
    kuv = uv.unsqueeze(-1) * freqs_pi
    phi = torch.cat([torch.sin(kuv), torch.cos(kuv)], dim=-1)
    H = (torch.bmm(phi[:B], W) * phi[B:]).sum(dim=-1)
    if bc_code != 2:
        L = 1.0 if bc_code == 0 else (1.0 - margin)
        us_uv = torch.clamp(uv * (1.0 / L), -1.0, 1.0)
        w_uv = torch.cos(1.5707963267948966 * us_uv)
        w_uv = w_uv * w_uv
        H = w_uv[:B] * w_uv[B:] * H
    return H


@torch.jit.script
def _jit_eval_sobolev_pair_chunk(
    u_c: torch.Tensor,
    v_c: torch.Tensor,
    W_ab: torch.Tensor,
    freqs_pi: torch.Tensor,
    bc_code: int,
    margin: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    B = u_c.shape[0]
    two_f = W_ab.shape[1]
    uv = torch.cat([u_c, v_c], dim=0)
    kuv = uv.unsqueeze(-1) * freqs_pi
    phi = torch.cat([torch.sin(kuv), torch.cos(kuv)], dim=-1)
    phi_v = phi[B:]
    out = torch.bmm(phi[:B], W_ab)
    Ha = (out[:, :, :two_f] * phi_v).sum(dim=-1)
    Hb = (out[:, :, two_f:] * phi_v).sum(dim=-1)
    if bc_code != 2:
        L = 1.0 if bc_code == 0 else (1.0 - margin)
        us_uv = torch.clamp(uv * (1.0 / L), -1.0, 1.0)
        w_uv = torch.cos(1.5707963267948966 * us_uv)
        w_uv = w_uv * w_uv
        w = w_uv[:B] * w_uv[B:]
        Ha = w * Ha
        Hb = w * Hb
    return Ha, Hb


@torch.jit.script
def _jit_sobolev_fwd_bwd_chunk(
    u_c: torch.Tensor,
    v_c: torch.Tensor,
    W: torch.Tensor,
    freqs_pi: torch.Tensor,
    gf_c: torch.Tensor,
    bc_code: int,
    margin: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes chunk forward value f_c and exact adjoints wrt u_c, v_c, and W."""
    B = u_c.shape[0]
    f_len = freqs_pi.shape[-1]
    uv = torch.cat([u_c, v_c], dim=0)
    kuv = uv.unsqueeze(-1) * freqs_pi
    s_all = torch.sin(kuv)
    c_all = torch.cos(kuv)
    su = s_all[:B]
    sv = s_all[B:]
    cu = c_all[:B]
    cv = c_all[B:]
    phi_all = torch.cat([s_all, c_all], dim=-1)
    phi_u = phi_all[:B]
    phi_v = phi_all[B:]

    Au = torch.bmm(phi_u, W)
    H = (Au * phi_v).sum(dim=-1)

    if bc_code != 2:
        w, dw_du, dw_dv = _jit_boundary_envelope_with_grad(u_c, v_c, bc_code, margin)
        f_c = w * H
        gH = gf_c * w
        du_env = gf_c * dw_du * H
        dv_env = gf_c * dw_dv * H
    else:
        f_c = H
        gH = gf_c
        du_env = torch.zeros_like(H)
        dv_env = torch.zeros_like(H)

    Av = torch.bmm(phi_v, W.transpose(-1, -2))
    du_H = gH * ((Av[:, :, :f_len] * cu - Av[:, :, f_len:] * su) * freqs_pi).sum(dim=-1)
    dv_H = gH * ((Au[:, :, :f_len] * cv - Au[:, :, f_len:] * sv) * freqs_pi).sum(dim=-1)
    dW = torch.bmm((phi_u * gH.unsqueeze(-1)).transpose(1, 2), phi_v)
    return f_c, du_env + du_H, dv_env + dv_H, dW


def eval_sobolev_stream_2d_np(
    u: np.ndarray,
    v: np.ndarray,
    coeffs: np.ndarray,
    freqs: Tuple[int, ...] = (1, 2),
    bc_mode: str = "compact_dirichlet",
    aniso_scale: float = 1.0,
    margin: float = 0.15,
    need_grad: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Evaluates 2D Sobolev stream potential and analytical gradients."""
    H = np.zeros_like(u, dtype=np.float64)
    dH_du = np.zeros_like(u, dtype=np.float64) if need_grad else None
    dH_dv = np.zeros_like(u, dtype=np.float64) if need_grad else None
    pi = np.pi
    sv_list = [np.sin(fy * pi * v) for fy in freqs]
    cv_list = [np.cos(fy * pi * v) for fy in freqs]

    for i, fx in enumerate(freqs):
        ku = fx * pi
        su = np.sin(ku * u)
        cu = np.cos(ku * u)
        for j, fy in enumerate(freqs):
            kv = fy * pi
            scale = float(aniso_scale) / (pi * np.sqrt(float(fx ** 2 + fy ** 2)))
            sv = sv_list[j]
            cv = cv_list[j]
            c0, c1, c2, c3 = coeffs[i, j] * scale
            H += c0 * su * sv + c1 * cu * cv + c2 * su * cv + c3 * cu * sv
            if need_grad:
                dH_du += ku * (c0 * cu * sv - c1 * su * cv + c2 * cu * cv - c3 * su * sv)
                dH_dv += kv * (c0 * su * cv - c1 * cu * sv - c2 * su * sv + c3 * cu * cv)

    if bc_mode in ("dirichlet", "compact_dirichlet"):
        if not need_grad:
            w, _, _ = boundary_envelope_np(u, v, bc_mode=bc_mode, margin=margin)
            return w * H, None, None
        w, dw_du, dw_dv = boundary_envelope_np(u, v, bc_mode=bc_mode, margin=margin)
        return w * H, dw_du * H + w * dH_du, dw_dv * H + w * dH_dv

    return H, dH_du, dH_dv


def _eval_sobolev_chunk_eager(
    u_c: torch.Tensor,
    v_c: torch.Tensor,
    W: torch.Tensor,
    freqs_pi: torch.Tensor,
    bc_mode: str,
    margin: float
) -> torch.Tensor:
    """Eager autograd-safe Sobolev evaluation with static tensor topology (safe under grad_checkpoint)."""
    ku = u_c.unsqueeze(-1) * freqs_pi
    kv = v_c.unsqueeze(-1) * freqs_pi
    phi_u = torch.cat([torch.sin(ku), torch.cos(ku)], dim=-1)
    phi_v = torch.cat([torch.sin(kv), torch.cos(kv)], dim=-1)
    H = (torch.bmm(phi_u, W) * phi_v).sum(dim=-1)
    if bc_mode in ("dirichlet", "compact_dirichlet"):
        H = boundary_envelope_torch(u_c, v_c, bc_mode=bc_mode, margin=margin) * H
    return H


def _eval_sobolev_pair_chunk_eager(
    u_c: torch.Tensor,
    v_c: torch.Tensor,
    W_ab: torch.Tensor,
    freqs_pi: torch.Tensor,
    bc_mode: str,
    margin: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eager autograd-safe dual Sobolev evaluation sharing trig + boundary envelope."""
    two_f = W_ab.shape[1]
    ku = u_c.unsqueeze(-1) * freqs_pi
    kv = v_c.unsqueeze(-1) * freqs_pi
    phi_u = torch.cat([torch.sin(ku), torch.cos(ku)], dim=-1)
    phi_v = torch.cat([torch.sin(kv), torch.cos(kv)], dim=-1)
    out = torch.bmm(phi_u, W_ab)
    Ha = (out[:, :, :two_f] * phi_v).sum(dim=-1)
    Hb = (out[:, :, two_f:] * phi_v).sum(dim=-1)
    if bc_mode in ("dirichlet", "compact_dirichlet"):
        w = boundary_envelope_torch(u_c, v_c, bc_mode=bc_mode, margin=margin)
        Ha = w * Ha
        Hb = w * Hb
    return Ha, Hb


def _eval_sobolev_chunk(
    u_c: torch.Tensor,
    v_c: torch.Tensor,
    W: torch.Tensor,
    freqs_pi: torch.Tensor
) -> torch.Tensor:
    """Evaluates bilinear Fourier stream sum for coordinate chunk (B, N_c)."""
    return _eval_sobolev_chunk_eager(u_c, v_c, W, freqs_pi, "none", 0.0)


def eval_sobolev_stream_2d_torch(
    u: torch.Tensor,
    v: torch.Tensor,
    coeffs: torch.Tensor,
    freqs: Tuple[int, ...] = (1, 2),
    bc_mode: str = "compact_dirichlet",
    aniso_scale: float = 1.0,
    margin: float = 0.15
) -> torch.Tensor:
    """Evaluates 2D Sobolev stream potential in PyTorch (supports unbatched & batched inputs)."""
    unbatched = (coeffs.ndim == 3)
    if unbatched:
        u_b = u.unsqueeze(0)
        v_b = v.unsqueeze(0)
        c_b = coeffs.unsqueeze(0)
    else:
        u_b = u
        v_b = v
        c_b = coeffs

    orig_shape = u_b.shape
    B = orig_shape[0]
    dtype = u_b.dtype
    device = u_b.device

    freqs_pi, scale_mat = _get_sobolev_constants(freqs, aniso_scale, device, dtype)
    c_b = c_b.to(device=device, dtype=dtype)
    W = _build_W_matrix(c_b, scale_mat)

    u_flat = u_b.reshape(B, -1)
    v_flat = v_b.reshape(B, -1)
    N_pts = u_flat.shape[1]
    bc_code = _bc_mode_to_code(bc_mode)
    margin_f = float(margin)
    use_jit = not torch.is_grad_enabled()

    chunk_size = _DEFAULT_SOBOLEV_CHUNK_SIZE
    if N_pts <= chunk_size:
        if use_jit:
            H_flat = _jit_eval_sobolev_chunk(u_flat, v_flat, W, freqs_pi, bc_code, margin_f)
        else:
            H_flat = _eval_sobolev_chunk_eager(u_flat, v_flat, W, freqs_pi, bc_mode, margin_f)
    else:
        if use_jit:
            chunks = [
                _jit_eval_sobolev_chunk(u_flat[:, s:s + chunk_size], v_flat[:, s:s + chunk_size], W, freqs_pi, bc_code, margin_f)
                for s in range(0, N_pts, chunk_size)
            ]
        else:
            chunks = [
                _eval_sobolev_chunk_eager(u_flat[:, s:s + chunk_size], v_flat[:, s:s + chunk_size], W, freqs_pi, bc_mode, margin_f)
                for s in range(0, N_pts, chunk_size)
            ]
        H_flat = torch.cat(chunks, dim=1)

    H = H_flat.reshape(orig_shape)
    return H.squeeze(0) if unbatched else H


def eval_sobolev_stream_2d_pair_torch(
    u: torch.Tensor,
    v: torch.Tensor,
    coeffs_a: torch.Tensor,
    coeffs_b: torch.Tensor,
    freqs: Tuple[int, ...] = (1, 2),
    bc_mode: str = "compact_dirichlet",
    aniso_scale: float = 1.0,
    margin: float = 0.15
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Jointly evaluates two 2D Sobolev potentials (a, b) sharing a single trig and boundary pass."""
    unbatched = (coeffs_a.ndim == 3)
    if unbatched:
        u_b = u.unsqueeze(0)
        v_b = v.unsqueeze(0)
        ca_b = coeffs_a.unsqueeze(0)
        cb_b = coeffs_b.unsqueeze(0)
    else:
        u_b = u
        v_b = v
        ca_b = coeffs_a
        cb_b = coeffs_b

    orig_shape = u_b.shape
    B = orig_shape[0]
    dtype = u_b.dtype
    device = u_b.device

    freqs_pi, scale_mat = _get_sobolev_constants(freqs, aniso_scale, device, dtype)
    W_a = _build_W_matrix(ca_b.to(device=device, dtype=dtype), scale_mat)
    W_b = _build_W_matrix(cb_b.to(device=device, dtype=dtype), scale_mat)
    W_ab = torch.cat([W_a, W_b], dim=-1)  # (B, 2F, 4F)

    u_flat = u_b.reshape(B, -1)
    v_flat = v_b.reshape(B, -1)
    N_pts = u_flat.shape[1]
    bc_code = _bc_mode_to_code(bc_mode)
    margin_f = float(margin)
    use_jit = not torch.is_grad_enabled()

    chunk_size = _DEFAULT_SOBOLEV_CHUNK_SIZE
    if N_pts <= chunk_size:
        if use_jit:
            Ha_flat, Hb_flat = _jit_eval_sobolev_pair_chunk(u_flat, v_flat, W_ab, freqs_pi, bc_code, margin_f)
        else:
            Ha_flat, Hb_flat = _eval_sobolev_pair_chunk_eager(u_flat, v_flat, W_ab, freqs_pi, bc_mode, margin_f)
    else:
        a_chunks, b_chunks = [], []
        for s in range(0, N_pts, chunk_size):
            if use_jit:
                ha_c, hb_c = _jit_eval_sobolev_pair_chunk(
                    u_flat[:, s:s + chunk_size], v_flat[:, s:s + chunk_size], W_ab, freqs_pi, bc_code, margin_f
                )
            else:
                ha_c, hb_c = _eval_sobolev_pair_chunk_eager(
                    u_flat[:, s:s + chunk_size], v_flat[:, s:s + chunk_size], W_ab, freqs_pi, bc_mode, margin_f
                )
            a_chunks.append(ha_c)
            b_chunks.append(hb_c)
        Ha_flat = torch.cat(a_chunks, dim=1)
        Hb_flat = torch.cat(b_chunks, dim=1)

    Ha = Ha_flat.reshape(orig_shape)
    Hb = Hb_flat.reshape(orig_shape)
    if unbatched:
        return Ha.squeeze(0), Hb.squeeze(0)
    return Ha, Hb


def eval_sobolev_stage_fwd_bwd_torch(
    u_flat: torch.Tensor,
    v_flat: torch.Tensor,
    W: torch.Tensor,
    freqs_pi: torch.Tensor,
    scale_mat: torch.Tensor,
    gf_flat: torch.Tensor,
    bc_code: int,
    margin_f: float,
    orig_shape: torch.Size
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytical forward evaluation and backward adjoints for a single shear stage."""
    N_pts = u_flat.shape[1]
    f_len = freqs_pi.shape[-1]
    chunk_size = _DEFAULT_SOBOLEV_CHUNK_SIZE
    if N_pts <= chunk_size:
        f_flat, du_flat, dv_flat, dW = _jit_sobolev_fwd_bwd_chunk(
            u_flat, v_flat, W, freqs_pi, gf_flat, bc_code, margin_f
        )
    else:
        f_chunks, du_chunks, dv_chunks = [], [], []
        dW = torch.zeros_like(W)
        for s in range(0, N_pts, chunk_size):
            fc, duc, dvc, dwc = _jit_sobolev_fwd_bwd_chunk(
                u_flat[:, s:s + chunk_size],
                v_flat[:, s:s + chunk_size],
                W,
                freqs_pi,
                gf_flat[:, s:s + chunk_size],
                bc_code,
                margin_f,
            )
            f_chunks.append(fc)
            du_chunks.append(duc)
            dv_chunks.append(dvc)
            dW = dW + dwc
        f_flat = torch.cat(f_chunks, dim=1)
        du_flat = torch.cat(du_chunks, dim=1)
        dv_flat = torch.cat(dv_chunks, dim=1)

    dc = torch.stack(
        [dW[:, :f_len, :f_len], dW[:, f_len:, f_len:], dW[:, :f_len, f_len:], dW[:, f_len:, :f_len]],
        dim=-1,
    ) * scale_mat
    return f_flat.reshape(orig_shape), du_flat.reshape(orig_shape), dv_flat.reshape(orig_shape), dc


class SymplecticCurlDiffeo3D_NP:
    """NumPy reference implementation of 3D volume-preserving shear splitting."""

    def __init__(
        self,
        freqs: Tuple[int, ...] = (1, 2),
        dt: float = 1.0,
        bc_mode: str = "compact_dirichlet",
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        strang_symmetric: bool = True,
        margin: float = 0.15
    ):
        self.freqs = freqs
        self.dt = float(dt)
        self.bc_mode = bc_mode
        self.spacing = tuple(float(s) for s in spacing)
        self.strang_symmetric = bool(strang_symmetric)
        self.margin = float(margin)

        sx, sy, sz = self.spacing
        s_mean = (sx + sy + sz) / 3.0
        self.aniso_scales = (
            s_mean / sy,
            s_mean / sz,
            s_mean / sz,
            s_mean / sx,
            s_mean / sx,
            s_mean / sy,
        )

    def _stage_forward(self, x, y, z, stage_idx, c_stage, dt_stage):
        sc = self.aniso_scales[stage_idx]
        if stage_idx == 0:
            f, _, _ = eval_sobolev_stream_2d_np(x, z, c_stage, self.freqs, self.bc_mode, sc, self.margin, need_grad=False)
            y = y + dt_stage * f
        elif stage_idx == 1:
            f, _, _ = eval_sobolev_stream_2d_np(x, y, c_stage, self.freqs, self.bc_mode, sc, self.margin, need_grad=False)
            z = z + dt_stage * f
        elif stage_idx == 2:
            f, _, _ = eval_sobolev_stream_2d_np(y, x, c_stage, self.freqs, self.bc_mode, sc, self.margin, need_grad=False)
            z = z + dt_stage * f
        elif stage_idx == 3:
            f, _, _ = eval_sobolev_stream_2d_np(y, z, c_stage, self.freqs, self.bc_mode, sc, self.margin, need_grad=False)
            x = x + dt_stage * f
        elif stage_idx == 4:
            f, _, _ = eval_sobolev_stream_2d_np(z, y, c_stage, self.freqs, self.bc_mode, sc, self.margin, need_grad=False)
            x = x + dt_stage * f
        elif stage_idx == 5:
            f, _, _ = eval_sobolev_stream_2d_np(z, x, c_stage, self.freqs, self.bc_mode, sc, self.margin, need_grad=False)
            y = y + dt_stage * f
        return x, y, z

    def forward(self, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, coeffs_list: Union[np.ndarray, List[np.ndarray]]):
        if isinstance(coeffs_list, np.ndarray) and coeffs_list.ndim == 4:
            coeffs_list = [coeffs_list]
        x, y, z = X.astype(np.float64).copy(), Y.astype(np.float64).copy(), Z.astype(np.float64).copy()

        for c_step in coeffs_list:
            if self.strang_symmetric:
                half_dt = 0.5 * self.dt
                for s_idx in range(6):
                    x, y, z = self._stage_forward(x, y, z, s_idx, c_step[s_idx], half_dt)
                for s_idx in reversed(range(6)):
                    x, y, z = self._stage_forward(x, y, z, s_idx, c_step[s_idx], half_dt)
            else:
                for s_idx in range(6):
                    x, y, z = self._stage_forward(x, y, z, s_idx, c_step[s_idx], self.dt)
        return x, y, z

    def inverse(self, X_new: np.ndarray, Y_new: np.ndarray, Z_new: np.ndarray, coeffs_list: Union[np.ndarray, List[np.ndarray]]):
        if isinstance(coeffs_list, np.ndarray) and coeffs_list.ndim == 4:
            coeffs_list = [coeffs_list]
        x, y, z = X_new.astype(np.float64).copy(), Y_new.astype(np.float64).copy(), Z_new.astype(np.float64).copy()

        for c_step in reversed(coeffs_list):
            if self.strang_symmetric:
                half_dt = -0.5 * self.dt
                for s_idx in range(6):
                    x, y, z = self._stage_forward(x, y, z, s_idx, c_step[s_idx], half_dt)
                for s_idx in reversed(range(6)):
                    x, y, z = self._stage_forward(x, y, z, s_idx, c_step[s_idx], half_dt)
            else:
                for s_idx in reversed(range(6)):
                    x, y, z = self._stage_forward(x, y, z, s_idx, c_step[s_idx], -self.dt)
        return x, y, z

    def exact_jacobian(self, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, coeffs_list: Union[np.ndarray, List[np.ndarray]]):
        if isinstance(coeffs_list, np.ndarray) and coeffs_list.ndim == 4:
            coeffs_list = [coeffs_list]
        N = X.size
        x, y, z = X.ravel().astype(np.float64).copy(), Y.ravel().astype(np.float64).copy(), Z.ravel().astype(np.float64).copy()
        J = np.zeros((N, 3, 3), dtype=np.float64)
        J[:, 0, 0] = 1.0
        J[:, 1, 1] = 1.0
        J[:, 2, 2] = 1.0

        def apply_stage_jac(x, y, z, J, s_idx, c_stage, dt_s):
            sc = self.aniso_scales[s_idx]
            if s_idx == 0:
                f, df_dx, df_dz = eval_sobolev_stream_2d_np(x, z, c_stage, self.freqs, self.bc_mode, sc, self.margin)
                y = y + dt_s * f
                J[:, 1, :] += dt_s * (df_dx[:, None] * J[:, 0, :] + df_dz[:, None] * J[:, 2, :])
            elif s_idx == 1:
                f, df_dx, df_dy = eval_sobolev_stream_2d_np(x, y, c_stage, self.freqs, self.bc_mode, sc, self.margin)
                z = z + dt_s * f
                J[:, 2, :] += dt_s * (df_dx[:, None] * J[:, 0, :] + df_dy[:, None] * J[:, 1, :])
            elif s_idx == 2:
                f, df_dy, df_dx = eval_sobolev_stream_2d_np(y, x, c_stage, self.freqs, self.bc_mode, sc, self.margin)
                z = z + dt_s * f
                J[:, 2, :] += dt_s * (df_dy[:, None] * J[:, 1, :] + df_dx[:, None] * J[:, 0, :])
            elif s_idx == 3:
                f, df_dy, df_dz = eval_sobolev_stream_2d_np(y, z, c_stage, self.freqs, self.bc_mode, sc, self.margin)
                x = x + dt_s * f
                J[:, 0, :] += dt_s * (df_dy[:, None] * J[:, 1, :] + df_dz[:, None] * J[:, 2, :])
            elif s_idx == 4:
                f, df_dz, df_dy = eval_sobolev_stream_2d_np(z, y, c_stage, self.freqs, self.bc_mode, sc, self.margin)
                x = x + dt_s * f
                J[:, 0, :] += dt_s * (df_dz[:, None] * J[:, 2, :] + df_dy[:, None] * J[:, 1, :])
            elif s_idx == 5:
                f, df_dz, df_dx = eval_sobolev_stream_2d_np(z, x, c_stage, self.freqs, self.bc_mode, sc, self.margin)
                y = y + dt_s * f
                J[:, 1, :] += dt_s * (df_dz[:, None] * J[:, 2, :] + df_dx[:, None] * J[:, 0, :])
            return x, y, z, J

        for c_step in coeffs_list:
            if self.strang_symmetric:
                half_dt = 0.5 * self.dt
                for s_idx in range(6):
                    x, y, z, J = apply_stage_jac(x, y, z, J, s_idx, c_step[s_idx], half_dt)
                for s_idx in reversed(range(6)):
                    x, y, z, J = apply_stage_jac(x, y, z, J, s_idx, c_step[s_idx], half_dt)
            else:
                for s_idx in range(6):
                    x, y, z, J = apply_stage_jac(x, y, z, J, s_idx, c_step[s_idx], self.dt)

        return J.reshape(X.shape + (3, 3))
