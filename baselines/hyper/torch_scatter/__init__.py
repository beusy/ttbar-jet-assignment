"""Minimal stand-in for torch_scatter, covering the two calls HyPER makes.

torch_scatter has no wheel for this torch version on macOS/MPS. HyPER uses
  scatter(src, index, reduce=...)   in HyPER/models/loss.py
  scatter_max(src, index)           in HyPER/evaluation/accuracy.py (1-D, validation metric only)
Both are reimplemented on top of torch / torch_geometric with the same semantics.
"""

import torch
from torch_geometric.utils import scatter as _pyg_scatter


def scatter(src, index, dim=0, out=None, dim_size=None, reduce="sum"):
    return _pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)


def scatter_max(src, index, dim=0, out=None, dim_size=None):
    assert src.dim() == 1 and dim == 0, "shim supports the 1-D case used by HyPER"
    n = int(index.max()) + 1 if dim_size is None else dim_size
    mx = torch.full((n,), float("-inf"), device=src.device, dtype=src.dtype)
    mx = mx.scatter_reduce(0, index, src, "amax", include_self=True)
    pos = torch.arange(src.numel(), device=src.device)
    cand = torch.where(src == mx[index], pos, torch.full_like(pos, src.numel()))
    arg = torch.full((n,), src.numel(), device=src.device, dtype=torch.long)
    arg = arg.scatter_reduce(0, index, cand, "amin", include_self=True)
    return mx, arg
