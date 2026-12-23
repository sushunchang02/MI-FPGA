"""Surrogate gradient for spike nonlinearity (atan, standard)."""
from __future__ import annotations

import torch


class _ATanSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float = 2.0):
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        a = ctx.alpha
        grad = grad_output * (a / 2.0) / (1.0 + (a * x).pow(2))
        return grad, None


def spike_fn(x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    return _ATanSpike.apply(x, alpha)
