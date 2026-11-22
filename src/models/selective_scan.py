import warnings

import torch
import torch.nn.functional as F

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _native_scan
except (ImportError, OSError):
    _native_scan = None

_warned = False


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                       delta_softplus=False, return_last_state=False):
    if u.ndim != 3 or delta.shape != u.shape or A.ndim != 2:
        raise ValueError('Expected u/delta [batch, channels, length] and A [channels, state].')
    if A.is_complex() or B.is_complex() or C.is_complex():
        raise ValueError('ProtoMA-Net uses real-valued state-space parameters.')
    dtype = u.dtype
    compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    u, delta, A, B, C = [x.to(compute_dtype) for x in (u, delta, A, B, C)]
    if delta_bias is not None:
        delta = delta + delta_bias.to(compute_dtype)[None, :, None]
    if delta_softplus:
        delta = F.softplus(delta)
    batch, channels, length = u.shape
    state = u.new_zeros(batch, channels, A.shape[1])

    def at(value, t):
        if value.ndim == 2:
            return value[None]
        if value.ndim == 3:
            return value[:, None, :, t]
        if value.ndim == 4 and channels % value.shape[1] == 0:
            return value[..., t].repeat_interleave(channels // value.shape[1], dim=1)
        raise ValueError('Invalid selective-scan B/C shape.')

    outputs = []
    for t in range(length):
        dt = delta[:, :, t, None]
        state = torch.exp(dt * A[None]) * state + dt * at(B, t) * u[:, :, t, None]
        outputs.append((state * at(C, t)).sum(-1))
    y = torch.stack(outputs, dim=-1)
    if D is not None:
        y = y + u * D.to(compute_dtype)[None, :, None]
    if z is not None:
        y = y * F.silu(z.to(compute_dtype))
    y = y.to(dtype)
    return (y, state) if return_last_state else y


def selective_scan_fn(u, *args, **kwargs):
    global _warned
    if _native_scan is not None and u.is_cuda:
        return _native_scan(u, *args, **kwargs)
    if not _warned:
        warnings.warn('Using differentiable PyTorch selective scan. The recurrence is unchanged; '
                      'install a compatible mamba-ssm CUDA build for faster training.', stacklevel=2)
        _warned = True
    return selective_scan_ref(u, *args, **kwargs)
