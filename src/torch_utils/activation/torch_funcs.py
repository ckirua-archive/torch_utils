"""
Pedagogical PyTorch activation helpers.

These functions mirror common activation math with explicit, readable implementations.
They are intended for teaching and experimentation, not production performance.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax along ``dim`` with max-subtraction for numerical stability."""
    x_max = x.amax(dim=dim, keepdim=True)
    e_x = torch.exp(x - x_max)
    return e_x / e_x.sum(dim=dim, keepdim=True)


def softmax_gradient(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Jacobian of softmax for each slice along batch dimensions: ``diag(s) - s s^T``."""
    s = softmax(x, dim=dim)
    if s.dim() < 2:
        raise ValueError("softmax_gradient expects at least 2 dimensions.")
    # Move softmax dim to last for a uniform batched outer-product layout.
    s_last = s.movedim(dim, -1)
    return torch.diag_embed(s_last) - s_last.unsqueeze(-1) * s_last.unsqueeze(-2)


def softplus(x: torch.Tensor) -> torch.Tensor:
    """Softplus; derivative is sigmoid."""
    return F.softplus(x)


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Standard logistic sigmoid."""
    return torch.sigmoid(x)


def sigmoid_stable(x: torch.Tensor) -> torch.Tensor:
    """Sigmoid via ``exp(-x) / (1 + exp(-x))``."""
    return torch.exp(-x) / (1.0 + torch.exp(-x))


def sigmoid_slow(x: torch.Tensor) -> torch.Tensor:
    """Piecewise formulation for better precision on wide ranges."""
    pos_mask = x >= 0
    neg_mask = ~pos_mask
    z = torch.zeros_like(x)
    z = torch.where(pos_mask, torch.exp(-x), torch.exp(x))
    top = torch.ones_like(x)
    top = torch.where(neg_mask, z, top)
    return top / (1.0 + z)


def sigmoid_gradient(x: torch.Tensor) -> torch.Tensor:
    """Derivative of sigmoid with respect to ``x``."""
    ex = torch.exp(-x)
    return ex / (ex + 1.0) ** 2


def tanh(x: torch.Tensor) -> torch.Tensor:
    """Hyperbolic tangent."""
    return torch.tanh(x)


def tanh_gradient(x: torch.Tensor) -> torch.Tensor:
    t = torch.tanh(x)
    return 1.0 - t * t


__all__: tuple[str, ...] = (
    "sigmoid",
    "sigmoid_gradient",
    "sigmoid_slow",
    "sigmoid_stable",
    "softmax",
    "softmax_gradient",
    "softplus",
    "tanh",
    "tanh_gradient",
)
