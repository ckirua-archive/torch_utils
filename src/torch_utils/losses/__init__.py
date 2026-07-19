"""Loss modules (native-backed where available)."""

from torch_utils.losses.custom import (
    LOSS_FUNCTIONS,
    AdjMAELoss1,
    AdjMAELoss2,
    AdjMAELoss3,
    AdjMSELoss1,
    AdjMSELoss2,
    AdjMSELoss3,
    get_loss_function,
)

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
