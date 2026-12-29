"""Table S29. Refit the outer models at the supplied validation epochs, using cached
joint arrays. Compare independent windows; an optional diagnostic repeats a legacy
index for a within-model check. Inputs require separate authorization.
"""
from pathlib import Path
import argparse, math
import pandas as pd
import numpy as np
import torch
from torch import nn
from scipy import stats
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_EP = 80
WIDTH = 64
OFFSETS = np.arange(-8, 9)
NW = len(OFFSETS)
C_IN = 128

def project_gr(C, D):
    zc = C - C.mean(axis=1, keepdims=True)
    var = (abs(zc) ** 2).mean(axis=1)
    coef = (zc.conj() * D).mean(axis=1) / var
    G = D.mean(axis=1, keepdims=True) + zc * coef[:, None]
    return G, D - G


def build_features(G_in, R_in, C, s, gap_arr, k_arr, L_arr):
    N = len(C)
    codes, uniques = pd.factorize(gap_arr)
    max_k = int(k_arr.max()) + int(np.abs(OFFSETS).max()) + 2
    table = np.full((len(uniques), max_k + 1), -1, dtype=np.int64)
    table[codes, k_arr] = np.arange(N, dtype=np.int64)
    idx = np.zeros((N, NW), dtype=np.int64)
    valid = np.zeros((N, NW), dtype=bool)
    for d_i, d in enumerate(OFFSETS):
        kk = k_arr + int(d)
        ok = (d == 0) | ((kk >= 0) & (kk <= max_k))
        got = table[codes, np.where(ok, kk, 0)]
        ok = ok & (got >= 0)
        idx[:, d_i] = np.where(ok, got, 0)
        valid[:, d_i] = ok
    Gn, Rn = G_in / s[:, None], R_in / s[:, None]
    Cn = (C - C.mean(axis=1, keepdims=True)) / s[:, None]
    feat = np.zeros((N, NW, C_IN), dtype=np.float32)
    feat[:, :, 0:21] = Gn.real[idx] * valid[:, :, None]
    feat[:, :, 21:42] = Gn.imag[idx] * valid[:, :, None]
    feat[:, :, 42:63] = Rn.real[idx] * valid[:, :, None]
    feat[:, :, 63:84] = Rn.imag[idx] * valid[:, :, None]
    feat[:, :, 84:105] = Cn.real[idx] * valid[:, :, None]
    feat[:, :, 105:126] = Cn.imag[idx] * valid[:, :, None]
    feat[:, :, 126] = valid.astype(np.float32)
    feat[:, :, 127] = (OFFSETS / 8.0)[None, :].astype(np.float32) * valid
    u = k_arr / (L_arr + 1.0)
    glob = np.column_stack([np.log1p(L_arr) / 4.0, 4 * u * (1 - u), u, np.log(L_arr) / 3.0]).astype(np.float32)
    return feat.transpose(0, 2, 1).copy(), glob


class ResBlock1D(nn.Module):
    def __init__(self, ch=96):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, 3, padding=1)
        self.n1 = nn.GroupNorm(8, ch)
        self.c2 = nn.Conv1d(ch, ch, 3, padding=1)
        self.n2 = nn.GroupNorm(8, ch)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.act(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return self.act(x + h)


class FromScratchTCN(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv1d(C_IN, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU())
        self.b1 = ResBlock1D(width)
        self.b2 = ResBlock1D(width)
        self.b3 = ResBlock1D(width)
        self.head = nn.Sequential(
            nn.Linear(width * 2 + 4, 256), nn.GELU(),
            nn.Linear(256, 256), nn.GELU(),
            nn.Linear(256, 42),
        )

    def forward(self, feat, glob):
        h = self.b3(self.b2(self.b1(self.inp(feat))))
        mask = feat[:, 126, :]
        msum = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        hmean = (h * mask[:, None, :]).sum(dim=2) / msum
        hc = h[:, :, 8]
        z = torch.cat([hmean, hc, glob], dim=1)
        out = self.head(z).view(-1, 21, 2)
        # Default init last layer has small weights -> initial output near small offsets around chord
        return out


def predict_px(net, feat_g, glob_g, C_g, s_g, idx):
    net.eval()
    with torch.no_grad():
        outs = []
        for s0 in range(0, len(idx), 1024):
            ii = idx[s0:s0 + 1024]
            out = net(feat_g[ii], glob_g[ii])
            p = C_g[ii] + s_g[ii][:, None] * torch.complex(out[..., 0], out[..., 1])
            outs.append(p)
        return torch.cat(outs, dim=0)


def fit_full(tr_idx, feat_g, glob_g, C_g, s_g, Y_g, seed, ep_star):
    torch.manual_seed(seed)
    net = FromScratchTCN(WIDTH).to(DEVICE)
    lr, wd = 1e-3, 1e-2
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    n = len(tr_idx)
    steps = max(1, math.ceil(n / 256)) * MAX_EP  # fixed T_max identical to inner curve schedule
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    tr_t = torch.tensor(tr_idx, dtype=torch.long, device=DEVICE)
    for ep in range(ep_star):
        net.train()
        perm = tr_t[torch.randperm(n, device=DEVICE)]
        for s0 in range(0, n, 256):
            bi = perm[s0:s0 + 256]
            out = net(feat_g[bi], glob_g[bi])
            pr = C_g[bi] + s_g[bi][:, None] * torch.complex(out[..., 0], out[..., 1])
            loss = ((pr.real - Y_g[bi].real) ** 2 + (pr.imag - Y_g[bi].imag) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
    net.eval()
    return net
