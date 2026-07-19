"""
Adjusted MSE/MAE losses (SSRN 3973086) — ``nn.Module`` wrappers around ``torch_utils._losses``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    import torch_utils._losses as _native
except ImportError as exc:  # pragma: no cover - exercised when wheel missing ext
    raise ImportError(
        "torch_utils._losses native extension is missing. Build with:\n"
        "  pip install -e . --no-build-isolation\n"
        "(requires torch and pybind11 in the environment; see docs/INSTALLATION.md)"
    ) from exc


class _NativeAdjLoss(nn.Module):
    """Thin wrapper binding a native loss ctor and its hyperparameter."""

    _native_name: str
    _param_name: str

    def __init__(self, param_value: float, reduction: str = "mean") -> None:
        super().__init__()
        if reduction != "mean":
            raise NotImplementedError("Only reduction='mean' is supported")
        native_cls = getattr(_native, self._native_name)
        self.loss_fn = native_cls(param_value)
        setattr(self, self._param_name, param_value)
        self.reduction = reduction

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(outputs, labels)

    def extra_repr(self) -> str:
        return f"{self._param_name}={getattr(self, self._param_name)}"


def _adj_loss(
    name: str,
    param_name: str,
    default: float,
    doc: str,
) -> type[_NativeAdjLoss]:
    def __init__(
        self,
        *args: float,
        reduction: str = "mean",
        **kwargs: float,
    ) -> None:
        if param_name in kwargs:
            param_value = kwargs[param_name]
        elif args:
            param_value = args[0]
        else:
            param_value = default
        _NativeAdjLoss.__init__(self, param_value, reduction)

    cls = type(
        name,
        (_NativeAdjLoss,),
        {
            "__doc__": doc,
            "__init__": __init__,
            "_native_name": name,
            "_param_name": param_name,
        },
    )
    __init__.__annotations__ = {param_name: float, "reduction": str, "return": None}
    return cls


AdjMSELoss1 = _adj_loss(
    "AdjMSELoss1",
    "alpha",
    2.0,
    "Step-function direction-adjusted MSE; see SSRN 3973086.",
)
AdjMSELoss2 = _adj_loss(
    "AdjMSELoss2",
    "beta",
    2.5,
    "Sigmoid-like direction-adjusted MSE.",
)
AdjMSELoss3 = _adj_loss(
    "AdjMSELoss3",
    "gamma",
    0.1,
    "ReLU-like direction-adjusted MSE.",
)
AdjMAELoss1 = _adj_loss(
    "AdjMAELoss1",
    "alpha",
    2.0,
    "Step-function direction-adjusted MAE.",
)
AdjMAELoss2 = _adj_loss(
    "AdjMAELoss2",
    "beta",
    2.5,
    "Sigmoid-like direction-adjusted MAE.",
)
AdjMAELoss3 = _adj_loss(
    "AdjMAELoss3",
    "gamma",
    0.1,
    "ReLU-like direction-adjusted MAE.",
)

LOSS_FUNCTIONS: dict[str, type[nn.Module]] = {
    "adj_mse_1": AdjMSELoss1,
    "adj_mse_2": AdjMSELoss2,
    "adj_mse_3": AdjMSELoss3,
    "adj_mae_1": AdjMAELoss1,
    "adj_mae_2": AdjMAELoss2,
    "adj_mae_3": AdjMAELoss3,
}


def get_loss_function(name: str, **kwargs) -> nn.Module:
    if name not in LOSS_FUNCTIONS:
        raise ValueError(f"Unknown loss: {name}. Available: {list(LOSS_FUNCTIONS)}")
    return LOSS_FUNCTIONS[name](**kwargs)


__all__: tuple[str, ...] = (
    "AdjMSELoss1",
    "AdjMSELoss2",
    "AdjMSELoss3",
    "AdjMAELoss1",
    "AdjMAELoss2",
    "AdjMAELoss3",
    "get_loss_function",
    "LOSS_FUNCTIONS",
)
