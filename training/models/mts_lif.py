"""MTS-LIF: multi-timescale LIF neuron group.

The channels of a feature map are split into G groups, each with its own
learnable membrane time constant (softplus-parameterized, log-spaced init),
so the network can mix fast dynamics (ERP transients) and slow dynamics
(oscillatory rhythms) within one layer. Applied along the LAST dimension
(time) of [B, F, ..., T] feature maps.

The per-group tau values are a first-class analysis output of the model
(which timescale dominates in which paradigm is a paper figure).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .surrogate import spike_fn


class MTSLIF(nn.Module):
    def __init__(self, channels: int, groups: int = 4,
                 tau_lo: float = 0.05, tau_hi: float = 0.80,
                 v_th: float = 1.0, learnable_tau: bool = True,
                 return_membrane: bool = False) -> None:
        super().__init__()
        self.channels = int(channels)
        self.groups = int(groups)
        self.v_th = float(v_th)
        self.return_membrane = bool(return_membrane)
        # decay per group: lo = fast (short memory), hi = slow (long memory)
        init = torch.linspace(tau_lo, tau_hi, groups)
        # softplus^{-1}(tau) init so tau stays positive when learnable
        init_inv = torch.log(torch.expm1(init.clamp(min=1e-3)))
        self.tau_raw = nn.Parameter(init_inv, requires_grad=learnable_tau)
        self.register_buffer("group_id", torch.arange(channels) % groups)

    def taus(self) -> torch.Tensor:
        """Current per-group decay values (for analysis/figures)."""
        return torch.nn.functional.softplus(self.tau_raw).clamp(0.02, 0.98)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, F, ..., T] — simulate along the last axis
        if x.dim() < 3:
            raise ValueError(f"MTSLIF expects [B,F,...,T], got {tuple(x.shape)}")
        tau_g = self.taus()[self.group_id]                     # [F]
        # x[..., t] drops the time axis -> tau needs one dim fewer than x
        shape = [1, self.channels] + [1] * max(0, x.dim() - 3)
        tau = tau_g.view(shape).to(x.device)
        mem = torch.zeros_like(x[..., 0])
        spikes = []
        mems = []
        for t in range(x.shape[-1]):
            mem = tau * mem + x[..., t]
            spk = spike_fn(mem - self.v_th)
            mem = mem * (1.0 - spk.detach())
            spikes.append(spk.unsqueeze(-1))
            mems.append(mem.unsqueeze(-1))
        if self.return_membrane:
            return torch.cat(spikes, dim=-1), torch.cat(mems, dim=-1)
        return torch.cat(spikes, dim=-1)

    def forward_rates(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).mean(dim=-1)
