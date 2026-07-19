#!/usr/bin/env python3
"""Minimal demo: editable-install from repo root, then run this file."""

from __future__ import annotations

import torch

from torch_utils.losses.custom import (
    AdjMAELoss1,
    AdjMSELoss1,
    AdjMSELoss2,
    AdjMSELoss3,
)

if __name__ == "__main__":
    out = torch.randn(8, 1)
    y = torch.randn(8, 1)

    for name, crit in (
        ("AdjMSELoss1", AdjMSELoss1()),
        ("AdjMSELoss2", AdjMSELoss2()),
        ("AdjMSELoss3", AdjMSELoss3()),
        ("AdjMAELoss1", AdjMAELoss1()),
    ):
        print(f"{name}: {float(crit(out, y)):.6f}")
