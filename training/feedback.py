import torch

def make_B(model, n_classes: int, seed: int = 1234, symmetric: bool = False):
    """Fixed random feedback matrices, one per spiking layer (e-prop).

    symmetric=True: initialize B from the frozen downstream transport
    (B3 = W_fc^T exact for the rate readout; B2/B1 first-order through
    sep_pw / spatial weights, dw kernel DC gain included) — aligns the
    pseudo-gradient with BPTT when starting from pretrained weights.
    """
    C = model._eprop_C
    F1 = model.temporal.weight.shape[0]
    FD = model.spatial.weight.shape[0]
    F2 = model.sep_pw.weight.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    B = {"B1": torch.randn(F1 * C, n_classes, generator=g),
         "B2": torch.randn(FD, n_classes, generator=g),
         "B3": torch.randn(F2, n_classes, generator=g)}
    if symmetric:
        with torch.no_grad():
            Wfc = model.fc.weight.detach().cpu()                    # [K,F2]
            Wpw = model.sep_pw.weight.detach().cpu().squeeze(-1).squeeze(-1)  # [F2,FD]
            Wdw = model.sep_dw.weight.detach().cpu()
            g_dw = Wdw.sum(dim=(-1, -2, -3))                        # [FD] DC gain
            B["B3"] = Wfc.T.contiguous()
            V = (Wfc @ Wpw) * g_dw.unsqueeze(0)                     # [K,FD]
            B2s = V.T.contiguous()                                  # [FD,K]
            B["B2"] = B2s
            Wsp = model.spatial.weight.detach().cpu().squeeze(1).squeeze(-1)  # [FD,C]
            D = FD // F1
            rows = []
            for j in range(F1):
                rows.append(Wsp[j * D:(j + 1) * D, :].T @ B2s[j * D:(j + 1) * D, :])
            B["B1"] = torch.cat(rows, dim=0).contiguous()           # [F1*C,K]
    return B
