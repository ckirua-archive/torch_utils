#!/usr/bin/env python3
"""Minimal demo: editable-install from repo root, then run this file."""

from __future__ import annotations

import torch

from torch_utils.activation import sigmoid, softmax, tanh

if __name__ == "__main__":
    x = torch.randn(2, 4)
    print("softmax row sums:", softmax(x, dim=-1).sum(dim=-1).tolist())
    print("sigmoid(0):", float(sigmoid(torch.tensor(0.0))))
    print("tanh(1):", float(tanh(torch.tensor(1.0))))
