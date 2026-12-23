"""Dual-modality spike encoder: temporal (delta) + rate channels.

Input x [B, C, T] (z-scored continuous EEG window) -> spikes [B, 2C, T]:

- temporal/delta channel pair: emits +1 when the per-channel increment
  x_t - x_{t-1} crosses +theta, -1 when it crosses -theta (carried as two
  non-negative planes). Captures ERP-family transient timing.
- the raw normalized signal itself is passed through a spiking read-in
  (sign-split: x+ and -x- planes thresholded at theta_rate) giving a
  rate-flavored channel pair that oscillation-family paradigms exploit.

theta values are relative to per-subject z-scored signals; both are
configurable and logged for the encoding-channel analysis (which paradigm
relies on which channel is a paper figure).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .surrogate import spike_fn


class DualSpikeEncoder(nn.Module):
    """Encoder with three modes:
    - dual:   multi-channel delta+rate spike planes (current default)
    - direct: passthrough — the continuous signal IS the current into the
              first spiking layer (Rathi-style direct coding; standard in
              modern SNNs, loses nothing to hard thresholding)
    - hybrid: both concatenated (4C spike planes + C continuous)
    """
    def __init__(self, theta_delta: float = 0.5, theta_rate: float = 0.5,
                 self_calibrate: bool = True, learnable_theta: bool = False,
                 mode: str = "dual") -> None:
        super().__init__()
        self.mode = str(mode).lower()
        self.self_calibrate = bool(self_calibrate)
        if learnable_theta:
            # per-threshold learnable (softplus-parameterized, stays positive)
            inv = lambda v: torch.log(torch.expm1(torch.tensor(float(v))))
            self.theta_delta = nn.Parameter(inv(theta_delta))
            self.theta_rate = nn.Parameter(inv(theta_rate))
            self._learnable = True
        else:
            self.theta_delta = float(theta_delta)
            self.theta_rate = float(theta_rate)
            self._learnable = False

    def _theta(self, name: str) -> float | torch.Tensor:
        t = getattr(self, name)
        return torch.nn.functional.softplus(t) if self._learnable else t

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T] -> [B, 4C, T] (delta+, delta-, rate+, rate-)
        # Self-calibrating thresholds: batch-level delta calibration (DeltaNorm)
        # equalizes delta scale ACROSS subjects while preserving within-subject
        # amplitude variation. Optionally the thresholds themselves are learned.
        if self.mode == "direct":
            return x
        dx = torch.diff(x, dim=-1, prepend=x[..., :1])
        if self.self_calibrate:
            dx = dx / (dx.std(dim=(0, -1), keepdim=True) + 1e-6)
        td = self._theta("theta_delta")
        tr = self._theta("theta_rate")
        # surrogate spike everywhere: forward is a hard threshold, backward lets
        # gradients reach learnable thresholds (and keeps a uniform code path)
        d_pos = spike_fn(dx - td)
        d_neg = spike_fn(-dx - td)
        r_pos = spike_fn(x - tr)
        r_neg = spike_fn(-x - tr)
        planes = torch.cat([d_pos, d_neg, r_pos, r_neg], dim=1)
        if self.mode == "hybrid":
            return torch.cat([planes, x], dim=1)
        return planes
