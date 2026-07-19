"""Smoke tests for ``torch_utils.activation.torch_funcs``."""

from __future__ import annotations

import pytest
import torch

from torch_utils.activation import (
    sigmoid,
    sigmoid_gradient,
    sigmoid_stable,
    softmax,
    softmax_gradient,
    softplus,
    tanh,
    tanh_gradient,
)


def test_softmax_rows_sum_to_one() -> None:
    x = torch.randn(4, 5)
    s = softmax(x, dim=-1)
    assert torch.allclose(s.sum(dim=-1), torch.ones(4))


def test_softmax_gradient_shape() -> None:
    x = torch.randn(2, 3)
    g = softmax_gradient(x, dim=-1)
    assert g.shape == (2, 3, 3)


def test_softmax_gradient_requires_two_dims() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        softmax_gradient(torch.tensor([1.0, 2.0]))


def test_sigmoid_stable_matches_sigmoid_neg_x() -> None:
    """``exp(-x)/(1+exp(-x))`` equals ``1/(1+exp(x))``, i.e. ``sigmoid(-x)``."""
    x = torch.linspace(-3.0, 3.0, 20)
    assert torch.allclose(sigmoid_stable(x), sigmoid(-x), rtol=1e-5, atol=1e-6)


def test_tanh_gradient_identity_at_zero() -> None:
    assert torch.allclose(tanh_gradient(torch.zeros(1)), torch.ones(1))


def test_sigmoid_gradient_positive() -> None:
    g = sigmoid_gradient(torch.linspace(-5.0, 5.0, 11))
    assert (g > 0).all()


def test_softplus_tanh_ranges() -> None:
    x = torch.tensor([-10.0, 0.0, 10.0])
    assert (softplus(x) >= 0).all()
    assert (tanh(x).abs() <= 1.0).all()
