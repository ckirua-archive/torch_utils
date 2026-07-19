"""
Pure-Python reference implementations (aligned with ``csrc/losses`` math).

Used in tests for parity checks only.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AdjMSELoss1Ref(nn.Module):
    def __init__(self, alpha: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        outputs = torch.squeeze(outputs)
        labels = torch.squeeze(labels)
        alpha = self.alpha
        loss = (outputs - labels) ** 2
        adj = torch.mul(outputs, labels)
        adj = torch.where(
            adj > 0,
            torch.full_like(adj, 1.0 / alpha),
            torch.full_like(adj, alpha),
        )
        return torch.mean(loss * adj)


class AdjMSELoss2Ref(nn.Module):
    def __init__(self, beta: float = 2.5) -> None:
        super().__init__()
        self.beta = beta

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        outputs = torch.squeeze(outputs)
        labels = torch.squeeze(labels)
        beta = self.beta
        loss = (outputs - labels) ** 2
        product = torch.mul(outputs, labels)
        adj_loss = beta - (beta - 0.5) / (1.0 + torch.exp(10000.0 * product))
        return torch.mean(beta * loss / (1.0 + adj_loss))


class AdjMSELoss3Ref(nn.Module):
    def __init__(self, gamma: float = 0.1) -> None:
        super().__init__()
        self.gamma = gamma

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        outputs = torch.squeeze(outputs)
        labels = torch.squeeze(labels)
        gamma = self.gamma
        loss = (outputs - labels) ** 2
        adj = torch.mul(outputs, labels)
        adj = torch.where(
            adj > 0,
            torch.full_like(adj, gamma),
            torch.full_like(adj, 1.0 + gamma),
        )
        return torch.mean(loss * adj)


class AdjMAELoss1Ref(nn.Module):
    def __init__(self, alpha: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        outputs = torch.squeeze(outputs)
        labels = torch.squeeze(labels)
        alpha = self.alpha
        loss = torch.abs(outputs - labels)
        adj = torch.mul(outputs, labels)
        adj = torch.where(
            adj > 0,
            torch.full_like(adj, 1.0 / alpha),
            torch.full_like(adj, alpha),
        )
        return torch.mean(loss * adj)


class AdjMAELoss2Ref(nn.Module):
    def __init__(self, beta: float = 2.5) -> None:
        super().__init__()
        self.beta = beta

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        outputs = torch.squeeze(outputs)
        labels = torch.squeeze(labels)
        beta = self.beta
        loss = torch.abs(outputs - labels)
        product = torch.mul(outputs, labels)
        adj_loss = beta - (beta - 0.5) / (1.0 + torch.exp(10000.0 * product))
        return torch.mean(beta * loss / (1.0 + adj_loss))


class AdjMAELoss3Ref(nn.Module):
    def __init__(self, gamma: float = 0.1) -> None:
        super().__init__()
        self.gamma = gamma

    def forward(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        outputs = torch.squeeze(outputs)
        labels = torch.squeeze(labels)
        gamma = self.gamma
        loss = torch.abs(outputs - labels)
        adj = torch.mul(outputs, labels)
        adj = torch.where(
            adj > 0,
            torch.full_like(adj, gamma),
            torch.full_like(adj, 1.0 + gamma),
        )
        return torch.mean(loss * adj)


__all__: tuple[str, ...] = (
    "AdjMSELoss1Ref",
    "AdjMSELoss2Ref",
    "AdjMSELoss3Ref",
    "AdjMAELoss1Ref",
    "AdjMAELoss2Ref",
    "AdjMAELoss3Ref",
)
