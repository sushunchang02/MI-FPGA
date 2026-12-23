"""SpikeEEGNet v0: EEGNet-skeleton spiking network with MTS-LIF activations.

Architecture (EEGNet-faithful, spiking):
  DualSpikeEncoder: [B, C, T] -> spikes [B, 4C, T]
  block1: temporal Conv2d (1×K) + BN + MTSLIF
  block2: depthwise spatial Conv2d (4C×1, D) + BN + MTSLIF + AvgPool(1×4)
  block3: separable Conv2d (1×K2) + BN + MTSLIF + AvgPool(1×8)
  head: spike-rate over time -> Flatten -> Linear -> classes

The backbone is paradigm-invariant; only the encoder sees raw EEG. Spike rate
regularization is expected by the trainer (SNN survival term).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import DualSpikeEncoder
from .mts_lif import MTSLIF


class SpikeEEGNet(nn.Module):
    def __init__(self, n_channels: int, n_times: int, num_classes: int,
                 F1: int = 8, D: int = 2, F2: int = 16,
                 kern1: int = 32, kern2: int = 16,
                 mts_groups: int = 4, v_th: float = 1.0,
                 tau_lo: float = 0.05, tau_hi: float = 0.80,
                 theta_delta: float = 0.5, theta_rate: float = 0.5,
                 learnable_theta: bool = False, encoder_mode: str = "dual",
                 analog_first: bool = False, readout: str = "spike",
                 learnable_tau: bool = True,
                 dropout: float = 0.25) -> None:
        super().__init__()
        self.encoder = DualSpikeEncoder(theta_delta, theta_rate,
                                        learnable_theta=learnable_theta,
                                        mode=encoder_mode)
        n_planes = {"dual": 4, "direct": 1, "hybrid": 5}[str(encoder_mode).lower()]
        C_enc = n_planes * n_channels
        # analog_first: block1 stays continuous (direct coding into block2's
        # spiking layer) — preserves amplitude resolution through the temporal
        # filter bank before any thresholding happens.
        self.analog_first = bool(analog_first)

        self.temporal = nn.Conv2d(1, F1, (1, kern1), padding=(0, kern1 // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.lif1 = MTSLIF(F1, groups=mts_groups, v_th=v_th, tau_lo=tau_lo, tau_hi=tau_hi,
                           learnable_tau=learnable_tau)

        self.spatial = nn.Conv2d(F1, F1 * D, (C_enc, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.lif2 = MTSLIF(F1 * D, groups=mts_groups, v_th=v_th, tau_lo=tau_lo, tau_hi=tau_hi,
                           learnable_tau=learnable_tau)
        self.pool1 = nn.AvgPool2d((1, 4))

        self.sep_dw = nn.Conv2d(F1 * D, F1 * D, (1, kern2), padding=(0, kern2 // 2),
                                groups=F1 * D, bias=False)
        self.sep_pw = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.readout = str(readout).lower()
        self.lif3 = MTSLIF(F2, groups=mts_groups, v_th=v_th, tau_lo=tau_lo, tau_hi=tau_hi,
                           learnable_tau=learnable_tau,
                           return_membrane=(self.readout == "membrane"))
        self.pool2 = nn.AvgPool2d((1, 8))

        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(F2, num_classes)   # rate readout: mean spike rate per F2 channel

    def forward(self, x: torch.Tensor) -> dict:
        # x: [B, C, T]
        spk_in = self.encoder(x)                     # [B, n_planes*C, T]
        y = spk_in.unsqueeze(1)                      # [B, 1, n_planes*C, T]
        b1 = self.bn1(self.temporal(y))
        s1 = b1 if self.analog_first else self.lif1(b1)
        s2 = self.lif2(self.bn2(self.spatial(s1)))
        s2 = self.pool1(s2)
        s3_out = self.lif3(self.bn3(self.sep_pw(self.sep_dw(s2))))
        if self.readout == "membrane":
            s3, memb = s3_out
            rates = self.pool2(memb).mean(dim=-1)          # analog membrane readout
        else:
            s3 = s3_out
            rates = self.pool2(s3).mean(dim=-1)            # [B, F2, T']
        feat = self.drop(rates.flatten(1))
        logits = self.fc(feat)
        spk_layers = [s2.mean(), s3.mean()] if self.analog_first else [s1.mean(), s2.mean(), s3.mean()]
        spikes = torch.stack(spk_layers)
        return {"logits": logits, "rates": rates, "spikes": spikes.mean(),
                "spike_rate_per_layer": spikes}

    def taus(self) -> dict:
        """Per-layer group taus — the mechanism-analysis figure data."""
        return {"lif1": self.lif1.taus().detach().cpu().tolist(),
                "lif2": self.lif2.taus().detach().cpu().tolist(),
                "lif3": self.lif3.taus().detach().cpu().tolist()}
