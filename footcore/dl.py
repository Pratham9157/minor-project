"""Deep-learning models + subject-wise CV training (PyTorch). Imported only where torch exists (Kaggle)."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- models

class ResBlock1d(nn.Module):
    def __init__(self, cin, cout, k=5, drop=0.1):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, padding=k // 2); self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, padding=k // 2); self.b2 = nn.BatchNorm1d(cout)
        self.sk = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        self.dp = nn.Dropout(drop)

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.dp(h)
        h = self.b2(self.c2(h))
        return F.relu(h + self.sk(x))


class StanceCNN(nn.Module):
    """1-D ResNet over a time-normalised stance (C sensors + duration channel)."""
    def __init__(self, cin, width=48, emb=64, drop=0.2):
        super().__init__()
        self.net = nn.Sequential(ResBlock1d(cin, width), nn.MaxPool1d(2), ResBlock1d(width, width * 2),
                                 nn.MaxPool1d(2), ResBlock1d(width * 2, width * 2))
        self.emb = nn.Sequential(nn.Linear(width * 4, emb), nn.ReLU(), nn.Dropout(drop))
        self.head = nn.Linear(emb, 1)

    def embed(self, x):
        h = self.net(x)
        return self.emb(torch.cat([h.mean(-1), h.amax(-1)], 1))

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(-1)


class ResBlock2d(nn.Module):
    def __init__(self, cin, cout, stride=1, drop=0.1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1); self.b2 = nn.BatchNorm2d(cout)
        self.sk = nn.Sequential(nn.Conv2d(cin, cout, 1, stride), nn.BatchNorm2d(cout)) if (cin != cout or stride != 1) else nn.Identity()
        self.dp = nn.Dropout2d(drop)

    def forward(self, x):
        h = self.dp(F.relu(self.b1(self.c1(x))))
        return F.relu(self.b2(self.c2(h)) + self.sk(x))


class MapCNN(nn.Module):
    """Small ResNet over canonical maps (C, 64, 32): peak / PTI / contact (+ optional onset)."""
    def __init__(self, cin=3, width=24, emb=64, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, width, 3, 1, 1), nn.BatchNorm2d(width), nn.ReLU(),
                                 ResBlock2d(width, width), ResBlock2d(width, width * 2, 2),
                                 ResBlock2d(width * 2, width * 4, 2), ResBlock2d(width * 4, width * 4, 2))
        self.emb = nn.Sequential(nn.Linear(width * 8, emb), nn.ReLU(), nn.Dropout(drop))
        self.head = nn.Linear(emb, 1)

    def embed(self, x):
        h = self.net(x)
        return self.emb(torch.cat([h.mean((-1, -2)), h.amax((-1, -2))], 1))

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(-1)


class VideoCNN(nn.Module):
    """(2+1)D network over the time-normalised stance video (1, T, 64, 32)."""
    def __init__(self, width=16, emb=64, drop=0.3):
        super().__init__()
        def blk(ci, co, st):
            return nn.Sequential(nn.Conv3d(ci, co, (1, 3, 3), (1, st, st), (0, 1, 1)), nn.BatchNorm3d(co), nn.ReLU(),
                                 nn.Conv3d(co, co, (3, 1, 1), 1, (1, 0, 0)), nn.BatchNorm3d(co), nn.ReLU())
        self.net = nn.Sequential(blk(1, width, 1), nn.MaxPool3d((2, 1, 1)), blk(width, width * 2, 2),
                                 nn.MaxPool3d((2, 1, 1)), blk(width * 2, width * 4, 2), blk(width * 4, width * 4, 2))
        self.emb = nn.Sequential(nn.Linear(width * 8, emb), nn.ReLU(), nn.Dropout(drop))
        self.head = nn.Linear(emb, 1)

    def embed(self, x):
        h = self.net(x)
        return self.emb(torch.cat([h.mean((-1, -2, -3)), h.amax((-1, -2, -3))], 1))

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(-1)


class MapAE(nn.Module):
    """Convolutional autoencoder for normative (healthy-only) modelling of canonical maps."""
    def __init__(self, cin=3, w=16, z=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(cin, w, 3, 2, 1), nn.ReLU(), nn.Conv2d(w, w * 2, 3, 2, 1), nn.ReLU(),
                                 nn.Conv2d(w * 2, w * 4, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(w * 4 * 8 * 4, z))
        self.dec_fc = nn.Linear(z, w * 4 * 8 * 4)
        self.dec = nn.Sequential(nn.ConvTranspose2d(w * 4, w * 2, 4, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(w * 2, w, 4, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(w, cin, 4, 2, 1))
        self.w = w

    def forward(self, x):
        h = self.dec_fc(self.enc(x)).view(-1, self.w * 4, 8, 4)
        return self.dec(h)


# ----------------------------------------------------------------------------- augmentation

def aug_stance(x: torch.Tensor) -> torch.Tensor:
    """x: (B, C, T). Channel gain jitter, small time warp, noise. Last channel (duration) untouched."""
    B, C, T = x.shape
    g = 1 + 0.15 * torch.randn(B, C - 1, 1, device=x.device)
    y = x.clone()
    y[:, :-1] = y[:, :-1] * g.clamp(0.6, 1.4)
    # time warp via grid_sample on a 1-row image
    shift = 0.06 * torch.randn(B, 1, device=x.device)
    base = torch.linspace(-1, 1, T, device=x.device)[None]
    grid = (base + shift * torch.sin(math.pi * (base + 1) / 2)).clamp(-1, 1)
    grid = torch.stack([grid, torch.zeros_like(grid)], -1)[:, None]          # (B,1,T,2)
    y = F.grid_sample(y[:, :, None], grid, align_corners=True)[:, :, 0]
    y[:, :-1] = y[:, :-1] + 0.01 * torch.randn_like(y[:, :-1])
    return y


def aug_map(x: torch.Tensor) -> torch.Tensor:
    """x: (B, C, H, W) or (B, 1, T, H, W). Small rotation/scale/shift; intensity gain. No flips (medial/lateral matter)."""
    B = x.shape[0]
    ang = (torch.rand(B, device=x.device) - 0.5) * math.radians(10)
    sc = 1 + (torch.rand(B, device=x.device) - 0.5) * 0.1
    tx = (torch.rand(B, device=x.device) - 0.5) * 0.06
    ty = (torch.rand(B, device=x.device) - 0.5) * 0.06
    th = torch.zeros(B, 2, 3, device=x.device)
    th[:, 0, 0] = sc * torch.cos(ang); th[:, 0, 1] = -sc * torch.sin(ang); th[:, 0, 2] = tx
    th[:, 1, 0] = sc * torch.sin(ang); th[:, 1, 1] = sc * torch.cos(ang); th[:, 1, 2] = ty
    if x.dim() == 4:
        grid = F.affine_grid(th, x.shape, align_corners=False)
        y = F.grid_sample(x, grid, align_corners=False)
    else:
        B_, C, T, H, W = x.shape
        xx = x.permute(0, 2, 1, 3, 4).reshape(B_, T * C, H, W)
        grid = F.affine_grid(th, xx.shape, align_corners=False)
        y = F.grid_sample(xx, grid, align_corners=False).reshape(B_, T, C, H, W).permute(0, 2, 1, 3, 4)
    gain = (1 + 0.1 * torch.randn(B, *([1] * (x.dim() - 1)), device=x.device)).clamp(0.7, 1.3)
    return y * gain


# ----------------------------------------------------------------------------- training

def train_binary(model, Xtr, ytr, wtr=None, Xva=None, yva=None, epochs=40, bs=128, lr=1e-3, wd=1e-3,
                 aug=None, patience=8, verbose=False):
    """Train with BCE (+ sample weights); early-stop on val loss if a val set is given. Returns best model."""
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * max(1, math.ceil(len(Xtr) / bs)))
    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.as_tensor(ytr, dtype=torch.float32)
    wtr_t = torch.as_tensor(wtr if wtr is not None else np.ones(len(ytr)), dtype=torch.float32)
    best, best_loss, bad = copy.deepcopy(model.state_dict()), 1e9, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = Xtr_t[idx].to(DEV); yb = ytr_t[idx].to(DEV); wb = wtr_t[idx].to(DEV)
            if aug is not None:
                xb = aug(xb)
            loss = (F.binary_cross_entropy_with_logits(model(xb), yb, reduction="none") * wb).sum() / wb.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if Xva is not None:
            p = predict(model, Xva)
            vl = float(F.binary_cross_entropy(torch.as_tensor(np.clip(p, 1e-5, 1 - 1e-5)), torch.as_tensor(yva, dtype=torch.float32)))
            if vl < best_loss - 1e-4:
                best_loss, best, bad = vl, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
            if verbose:
                print(f"ep {ep} val {vl:.4f}")
    if Xva is not None:
        model.load_state_dict(best)
    return model


@torch.no_grad()
def predict(model, X, bs=512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(torch.as_tensor(X[i:i + bs], dtype=torch.float32).to(DEV))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


@torch.no_grad()
def embed(model, X, bs=512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(model.embed(torch.as_tensor(X[i:i + bs], dtype=torch.float32).to(DEV)).cpu().numpy())
    return np.concatenate(out)


def subject_balanced_weights(subj: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Each subject contributes equal total weight, and both classes contribute equal total weight."""
    import pandas as pd
    s = pd.Series(subj)
    w = 1.0 / s.map(s.value_counts()).to_numpy(float)
    for c in (0, 1):
        m = y == c
        if m.any():
            w[m] *= 0.5 / w[m].sum()
    return w * len(w)


def normalize_stances(x: np.ndarray) -> np.ndarray:
    """(N, T, C+1) -> (N, C+1, T); sensor channels divided by the stance's max summed load (unit-free)."""
    s = x[..., :-1]
    tot = s.sum(-1).max(-1, keepdims=True)[..., None]
    s = s / np.maximum(tot, 1e-6)
    d = x[..., -1:] / 1.0
    return np.concatenate([s, d], -1).transpose(0, 2, 1).astype(np.float32)
