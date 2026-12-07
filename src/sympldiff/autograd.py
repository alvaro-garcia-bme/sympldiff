from typing import Tuple, List
import torch
from .operators import (
    _DEFAULT_SOBOLEV_CHUNK_SIZE,
    _get_sobolev_constants,
    _bc_mode_to_code,
    _build_W_matrix,
    _jit_eval_sobolev_chunk,
    _jit_sobolev_fwd_bwd_chunk,
)


def _get_stage_schedule(strang_symmetric: bool, dt: float) -> List[Tuple[int, float]]:
    if strang_symmetric:
        half_dt = 0.5 * dt
        forward_seq = [(s, half_dt) for s in range(6)]
        backward_seq = [(s, half_dt) for s in reversed(range(6))]
        return forward_seq + backward_seq
    return [(s, dt) for s in range(6)]


@torch.jit.script
def _eval_flat_jit(
    u_f: torch.Tensor,
    v_f: torch.Tensor,
    W: torch.Tensor,
    freqs_pi: torch.Tensor,
    bc_code: int,
    margin_f: float,
    chunk_size: int
) -> torch.Tensor:
    N_pts = u_f.shape[1]
    if N_pts <= chunk_size:
        return _jit_eval_sobolev_chunk(u_f, v_f, W, freqs_pi, bc_code, margin_f)
    chunks: List[torch.Tensor] = []
    for s in range(0, N_pts, chunk_size):
        e = min(s + chunk_size, N_pts)
        chunks.append(_jit_eval_sobolev_chunk(u_f[:, s:e], v_f[:, s:e], W, freqs_pi, bc_code, margin_f))
    return torch.cat(chunks, dim=1)


@torch.jit.script
def _fwd_bwd_flat_jit(
    u_f: torch.Tensor,
    v_f: torch.Tensor,
    W: torch.Tensor,
    freqs_pi: torch.Tensor,
    scale_s: torch.Tensor,
    gf_f: torch.Tensor,
    bc_code: int,
    margin_f: float,
    chunk_size: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N_pts = u_f.shape[1]
    f_len = freqs_pi.shape[-1]
    if N_pts <= chunk_size:
        f_flat, du_flat, dv_flat, dW = _jit_sobolev_fwd_bwd_chunk(
            u_f, v_f, W, freqs_pi, gf_f, bc_code, margin_f
        )
    else:
        f_chunks: List[torch.Tensor] = []
        du_chunks: List[torch.Tensor] = []
        dv_chunks: List[torch.Tensor] = []
        dW = torch.zeros_like(W)
        for s in range(0, N_pts, chunk_size):
            e = min(s + chunk_size, N_pts)
            fc, duc, dvc, dwc = _jit_sobolev_fwd_bwd_chunk(
                u_f[:, s:e], v_f[:, s:e], W, freqs_pi, gf_f[:, s:e], bc_code, margin_f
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
    ) * scale_s
    return f_flat, du_flat, dv_flat, dc


@torch.jit.script
def _jit_reversible_symplectic_fwd(
    x_f: torch.Tensor,
    y_f: torch.Tensor,
    z_f: torch.Tensor,
    W_all: torch.Tensor,
    freqs_pi: torch.Tensor,
    step_order: List[int],
    stage_indices: List[int],
    stage_dts: List[float],
    bc_code: int,
    margin_f: float,
    chunk_size: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_stages = len(stage_indices)
    for step in step_order:
        for k in range(n_stages):
            s_idx = stage_indices[k]
            dt_s = stage_dts[k]
            W = W_all[:, step, s_idx]
            if s_idx == 0:
                y_f = y_f + dt_s * _eval_flat_jit(x_f, z_f, W, freqs_pi, bc_code, margin_f, chunk_size)
            elif s_idx == 1:
                z_f = z_f + dt_s * _eval_flat_jit(x_f, y_f, W, freqs_pi, bc_code, margin_f, chunk_size)
            elif s_idx == 2:
                z_f = z_f + dt_s * _eval_flat_jit(y_f, x_f, W, freqs_pi, bc_code, margin_f, chunk_size)
            elif s_idx == 3:
                x_f = x_f + dt_s * _eval_flat_jit(y_f, z_f, W, freqs_pi, bc_code, margin_f, chunk_size)
            elif s_idx == 4:
                x_f = x_f + dt_s * _eval_flat_jit(z_f, y_f, W, freqs_pi, bc_code, margin_f, chunk_size)
            elif s_idx == 5:
                y_f = y_f + dt_s * _eval_flat_jit(z_f, x_f, W, freqs_pi, bc_code, margin_f, chunk_size)
    return x_f, y_f, z_f


@torch.jit.script
def _jit_reversible_symplectic_bwd(
    x_f: torch.Tensor,
    y_f: torch.Tensor,
    z_f: torch.Tensor,
    gx_f: torch.Tensor,
    gy_f: torch.Tensor,
    gz_f: torch.Tensor,
    W_all: torch.Tensor,
    freqs_pi: torch.Tensor,
    scale_6: torch.Tensor,
    grad_coeffs: torch.Tensor,
    rev_step_order: List[int],
    rev_stage_indices: List[int],
    rev_stage_dts: List[float],
    bc_code: int,
    margin_f: float,
    chunk_size: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_stages = len(rev_stage_indices)
    for step in rev_step_order:
        for k in range(n_stages):
            s_idx = rev_stage_indices[k]
            dt_s = rev_stage_dts[k]
            W = W_all[:, step, s_idx]
            scale_s = scale_6[s_idx]
            if s_idx == 0:
                f_v, du, dv, dc = _fwd_bwd_flat_jit(
                    x_f, z_f, W, freqs_pi, scale_s, gy_f * dt_s, bc_code, margin_f, chunk_size
                )
                y_f = y_f - dt_s * f_v
                gx_f = gx_f + du
                gz_f = gz_f + dv
                grad_coeffs[:, step, 0] = grad_coeffs[:, step, 0] + dc
            elif s_idx == 1:
                f_v, du, dv, dc = _fwd_bwd_flat_jit(
                    x_f, y_f, W, freqs_pi, scale_s, gz_f * dt_s, bc_code, margin_f, chunk_size
                )
                z_f = z_f - dt_s * f_v
                gx_f = gx_f + du
                gy_f = gy_f + dv
                grad_coeffs[:, step, 1] = grad_coeffs[:, step, 1] + dc
            elif s_idx == 2:
                f_v, du, dv, dc = _fwd_bwd_flat_jit(
                    y_f, x_f, W, freqs_pi, scale_s, gz_f * dt_s, bc_code, margin_f, chunk_size
                )
                z_f = z_f - dt_s * f_v
                gy_f = gy_f + du
                gx_f = gx_f + dv
                grad_coeffs[:, step, 2] = grad_coeffs[:, step, 2] + dc
            elif s_idx == 3:
                f_v, du, dv, dc = _fwd_bwd_flat_jit(
                    y_f, z_f, W, freqs_pi, scale_s, gx_f * dt_s, bc_code, margin_f, chunk_size
                )
                x_f = x_f - dt_s * f_v
                gy_f = gy_f + du
                gz_f = gz_f + dv
                grad_coeffs[:, step, 3] = grad_coeffs[:, step, 3] + dc
            elif s_idx == 4:
                f_v, du, dv, dc = _fwd_bwd_flat_jit(
                    z_f, y_f, W, freqs_pi, scale_s, gx_f * dt_s, bc_code, margin_f, chunk_size
                )
                x_f = x_f - dt_s * f_v
                gz_f = gz_f + du
                gy_f = gy_f + dv
                grad_coeffs[:, step, 4] = grad_coeffs[:, step, 4] + dc
            elif s_idx == 5:
                f_v, du, dv, dc = _fwd_bwd_flat_jit(
                    z_f, x_f, W, freqs_pi, scale_s, gy_f * dt_s, bc_code, margin_f, chunk_size
                )
                y_f = y_f - dt_s * f_v
                gz_f = gz_f + du
                gx_f = gx_f + dv
                grad_coeffs[:, step, 5] = grad_coeffs[:, step, 5] + dc
    return gx_f, gy_f, gz_f, grad_coeffs


class ReversibleSymplecticCurlFunction(torch.autograd.Function):
    """Custom autograd function reconstructing coordinate states dynamically in backward pass."""

    @staticmethod
    def forward(
        ctx,
        x_in: torch.Tensor,
        y_in: torch.Tensor,
        z_in: torch.Tensor,
        coeffs: torch.Tensor,
        freqs: Tuple[int, ...] = (1, 2),
        dt: float = 1.0,
        bc_mode: str = "compact_dirichlet",
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        strang_symmetric: bool = True,
        margin: float = 0.15,
        inverse: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        sx, sy, sz = [float(s) for s in spacing]
        s_mean = (sx + sy + sz) / 3.0
        aniso_scales = (
            s_mean / sy,
            s_mean / sz,
            s_mean / sz,
            s_mean / sx,
            s_mean / sx,
            s_mean / sy,
        )

        batched = (coeffs.ndim == 6)
        orig_shape = x_in.shape
        coord_dtype = x_in.dtype
        device = x_in.device

        c_b = coeffs if batched else coeffs.unsqueeze(0)
        c_work = c_b.to(device=device, dtype=coord_dtype)
        B = c_work.shape[0]
        n_steps = c_work.shape[1]

        x_b = x_in if batched else x_in.unsqueeze(0)
        y_b = y_in if batched else y_in.unsqueeze(0)
        z_b = z_in if batched else z_in.unsqueeze(0)
        x_f = x_b.reshape(B, -1).clone()
        y_f = y_b.reshape(B, -1).clone()
        z_f = z_b.reshape(B, -1).clone()

        freqs_pi, scale_base = _get_sobolev_constants(freqs, 1.0, device, coord_dtype)
        scale_6 = torch.cat(
            [_get_sobolev_constants(freqs, sc, device, coord_dtype)[1] for sc in aniso_scales],
            dim=0,
        )  # (6, F, F, 1)

        with torch.no_grad():
            W_all = _build_W_matrix(c_work, scale_6.unsqueeze(0).unsqueeze(0))
            dt_eff = -float(dt) if inverse else float(dt)
            schedule = _get_stage_schedule(strang_symmetric, dt_eff)
            step_order = list(reversed(range(n_steps))) if inverse else list(range(n_steps))
            stage_order = list(reversed(schedule)) if inverse else schedule
            stage_indices = [s for s, _ in stage_order]
            stage_dts = [float(d) for _, d in stage_order]
            bc_code = _bc_mode_to_code(bc_mode)

            x_f, y_f, z_f = _jit_reversible_symplectic_fwd(
                x_f, y_f, z_f, W_all, freqs_pi,
                step_order, stage_indices, stage_dts,
                bc_code, float(margin), _DEFAULT_SOBOLEV_CHUNK_SIZE
            )

        x_out = x_f.reshape(orig_shape) if batched else x_f.squeeze(0).reshape(orig_shape)
        y_out = y_f.reshape(orig_shape) if batched else y_f.squeeze(0).reshape(orig_shape)
        z_out = z_f.reshape(orig_shape) if batched else z_f.squeeze(0).reshape(orig_shape)

        ctx.save_for_backward(x_f, y_f, z_f, W_all, freqs_pi, scale_6)
        ctx.coeffs_dtype = coeffs.dtype
        ctx.orig_shape = orig_shape
        ctx.batched = batched
        ctx.n_steps = n_steps
        ctx.coeffs_shape = coeffs.shape
        ctx.dt = float(dt)
        ctx.bc_code = bc_code
        ctx.strang_symmetric = strang_symmetric
        ctx.margin = float(margin)
        ctx.inverse = inverse
        return x_out, y_out, z_out

    @staticmethod
    def backward(ctx, grad_x, grad_y, grad_z):
        x_f, y_f, z_f, W_all, freqs_pi, scale_6 = ctx.saved_tensors
        batched = ctx.batched
        orig_shape = ctx.orig_shape
        n_steps = ctx.n_steps
        B = x_f.shape[0]
        F_len = freqs_pi.shape[-1]

        dt_eff = -ctx.dt if ctx.inverse else ctx.dt
        schedule = _get_stage_schedule(ctx.strang_symmetric, dt_eff)
        rev_step_order = list(range(n_steps)) if ctx.inverse else list(reversed(range(n_steps)))
        rev_stage_order = schedule if ctx.inverse else list(reversed(schedule))
        rev_stage_indices = [s for s, _ in rev_stage_order]
        rev_stage_dts = [float(d) for _, d in rev_stage_order]

        gx_f = (grad_x if batched else grad_x.unsqueeze(0)).detach().reshape(B, -1).to(x_f.dtype) if grad_x is not None else torch.zeros_like(x_f)
        gy_f = (grad_y if batched else grad_y.unsqueeze(0)).detach().reshape(B, -1).to(x_f.dtype) if grad_y is not None else torch.zeros_like(x_f)
        gz_f = (grad_z if batched else grad_z.unsqueeze(0)).detach().reshape(B, -1).to(x_f.dtype) if grad_z is not None else torch.zeros_like(x_f)

        with torch.no_grad():
            grad_coeffs_b = torch.zeros((B, n_steps, 6, F_len, F_len, 4), device=x_f.device, dtype=x_f.dtype)
            gx_f, gy_f, gz_f, grad_coeffs_b = _jit_reversible_symplectic_bwd(
                x_f, y_f, z_f, gx_f, gy_f, gz_f, W_all, freqs_pi, scale_6, grad_coeffs_b,
                rev_step_order, rev_stage_indices, rev_stage_dts,
                ctx.bc_code, ctx.margin, _DEFAULT_SOBOLEV_CHUNK_SIZE
            )

        gx = gx_f.reshape(orig_shape) if batched else gx_f.squeeze(0).reshape(orig_shape)
        gy = gy_f.reshape(orig_shape) if batched else gy_f.squeeze(0).reshape(orig_shape)
        gz = gz_f.reshape(orig_shape) if batched else gz_f.squeeze(0).reshape(orig_shape)
        grad_coeffs = grad_coeffs_b if batched else grad_coeffs_b.squeeze(0)
        return gx, gy, gz, grad_coeffs.to(dtype=ctx.coeffs_dtype), None, None, None, None, None, None, None
