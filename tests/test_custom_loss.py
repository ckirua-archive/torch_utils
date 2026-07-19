"""Tests for native-backed adjusted losses and reference parity."""

from __future__ import annotations

import pytest
import torch

from torch_utils.losses.custom import (
    AdjMAELoss1,
    AdjMAELoss2,
    AdjMAELoss3,
    AdjMSELoss1,
    AdjMSELoss2,
    AdjMSELoss3,
    get_loss_function,
)
from torch_utils.losses.reference import (
    AdjMAELoss1Ref,
    AdjMAELoss2Ref,
    AdjMAELoss3Ref,
    AdjMSELoss1Ref,
    AdjMSELoss2Ref,
    AdjMSELoss3Ref,
)


@pytest.mark.parametrize(
    "native_cls, ref_cls, kwargs",
    [
        (AdjMSELoss1, AdjMSELoss1Ref, {"alpha": 2.0}),
        (AdjMSELoss2, AdjMSELoss2Ref, {"beta": 2.5}),
        (AdjMSELoss3, AdjMSELoss3Ref, {"gamma": 0.1}),
    ],
)
def test_mse_native_matches_reference(
    native_cls: type,
    ref_cls: type,
    kwargs: dict,
) -> None:
    torch.manual_seed(42)
    out = torch.randn(100, 1, requires_grad=True)
    y = torch.randn(100, 1)
    n = native_cls(**kwargs)
    r = ref_cls(**{k: v for k, v in kwargs.items()})
    torch.testing.assert_close(n(out, y), r(out, y), rtol=0, atol=0)


@pytest.mark.parametrize(
    "native_cls, ref_cls, kwargs",
    [
        (AdjMAELoss1, AdjMAELoss1Ref, {"alpha": 2.0}),
        (AdjMAELoss2, AdjMAELoss2Ref, {"beta": 2.5}),
        (AdjMAELoss3, AdjMAELoss3Ref, {"gamma": 0.1}),
    ],
)
def test_mae_native_matches_reference(
    native_cls: type,
    ref_cls: type,
    kwargs: dict,
) -> None:
    torch.manual_seed(42)
    out = torch.randn(100, 1, requires_grad=True)
    y = torch.randn(100, 1)
    n = native_cls(**kwargs)
    r = ref_cls(**{k: v for k, v in kwargs.items()})
    torch.testing.assert_close(n(out, y), r(out, y), rtol=0, atol=0)


@pytest.mark.parametrize(
    "name, kwargs",
    [
        ("adj_mse_1", {"alpha": 1.5}),
        ("adj_mae_3", {"gamma": 0.2}),
    ],
)
def test_get_loss_function(name: str, kwargs: dict) -> None:
    crit = get_loss_function(name, **kwargs)
    out = torch.randn(4, 1, requires_grad=True)
    y = torch.randn(4, 1)
    loss = crit(out, y)
    assert loss.shape == ()
    loss.backward()
    assert out.grad is not None


def test_adj_mae_forward_backward() -> None:
    crit = AdjMAELoss1(alpha=2.0)
    out = torch.randn(8, 1, requires_grad=True)
    y = torch.randn(8, 1)
    loss = crit(out, y)
    assert loss.shape == ()
    assert torch.isfinite(loss)
    loss.backward()
    assert out.grad is not None


def test_adj_mse_loss1_forward_is_scalar() -> None:
    crit = AdjMSELoss1(alpha=2.0)
    out = torch.randn(8, 1, requires_grad=True)
    y = torch.randn(8, 1)
    loss = crit(out, y)
    assert loss.shape == ()
    assert torch.isfinite(loss)
    loss.backward()
    assert out.grad is not None


def test_reduction_non_mean_raises() -> None:
    with pytest.raises(NotImplementedError):
        AdjMSELoss1(reduction="sum")
