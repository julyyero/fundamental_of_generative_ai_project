"""Diffusion model to reconstruct the missing bins of the power spectra P(k).

Trained on the CORRUPTED training spectra only (same split as
reference_baselines.ipynb). The clean file is only opened at the end to
compute the error.

Output: outputs/pk_diffusion_recon.npy  (2000, 500) reconstructed log10 P(k)
        outputs/pk_diffusion_std.npy    (2000, 500) std over the samples (uncertainty)
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn

from common import (DATA_DIR, OUT_DIR, make_schedule, TimeMLP, diffusion_loss, get_device,
                    make_ema, quad_betas, sample_ddpm, update_ema)

EPOCHS = 400
BATCH = 64
LR = 1e-3
T = 100            # number of diffusion steps
N_SAMPLES = 10     # samples per spectrum, we keep the median
CLIP = 5.0         # clip of the predicted x0 (in standard deviations)
HIDE = (0.1, 0.9)  # fraction of the observed bins hidden during training


# ---------------------------------------------------------------- interpolation
def interp_fill(z, mask, logk):
    """linear interpolation in log k of the values where mask = 1 (like the
    interpolation baseline). z, mask: tensors (B, 1, 500)."""
    z_np = z[:, 0].detach().cpu().numpy()
    m_np = mask[:, 0].cpu().numpy() > 0
    out = np.zeros_like(z_np)
    for i in range(len(z_np)):
        if m_np[i].any():
            out[i] = np.interp(logk, logk[m_np[i]], z_np[i, m_np[i]])
    return torch.tensor(out, device=z.device)[:, None]


# ---------------------------------------------------------------- network
class ResBlock1d(nn.Module):
    """residual block inspired by DiffWave: dilated convolution along k with a
    gated activation, plus the mean over k (so each bin sees the global shape)."""

    def __init__(self, C, dilation, side_ch):
        super().__init__()
        self.temb = nn.Linear(C, C)
        self.glob = nn.Linear(C, C)
        self.conv = nn.Conv1d(C, 2 * C, 3, padding=dilation, dilation=dilation)
        self.side = nn.Conv1d(side_ch, 2 * C, 1)
        self.out = nn.Conv1d(C, 2 * C, 1)

    def forward(self, x, temb, side):
        h = x + self.temb(temb)[:, :, None]
        h = h + self.glob(h.mean(-1))[:, :, None]
        h = self.conv(h) + self.side(side)
        a, b = h.chunk(2, 1)
        h = self.out(torch.tanh(a) * torch.sigmoid(b))
        res, skip = h.chunk(2, 1)
        return (x + res) / math.sqrt(2), skip


class PkDenoiser(nn.Module):
    """predicts the noise from [noisy values, context, context mask, log k,
    interpolation of the context] and the step t"""

    def __init__(self, logk, C=64, n_layers=16):
        super().__init__()
        lk = torch.tensor(logk, dtype=torch.float32)
        self.register_buffer("lk_raw", lk)
        self.register_buffer("lk", ((lk - lk.mean()) / lk.std())[None, None])
        self.inp = nn.Conv1d(5, C, 1)
        self.time = TimeMLP(C)
        self.blocks = nn.ModuleList([ResBlock1d(C, 2 ** (i % 8), side_ch=4) for i in range(n_layers)])
        self.head = nn.Sequential(nn.SiLU(), nn.Conv1d(C, C, 1), nn.SiLU(), nn.Conv1d(C, 1, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, xt, cond, cmask, t):
        lk = self.lk.expand(xt.shape[0], 1, -1)
        fill = interp_fill(cond, cmask, self.lk_raw.cpu().numpy())
        side = torch.cat([cond, cmask, lk, fill], 1)
        h = self.inp(torch.cat([xt, side], 1))
        temb = self.time(t)
        skip = 0
        for blk in self.blocks:
            h, s = blk(h, temb, side)
            skip = skip + s
        return self.head(skip / math.sqrt(len(self.blocks)))


def hide_some(obs):
    """hide a random fraction (between HIDE[0] and HIDE[1]) of the observed bins.
    returns (context mask, target mask)"""
    r = torch.empty(obs.shape[0], 1, 1, device=obs.device).uniform_(*HIDE)
    hidden = ((torch.rand_like(obs) < r) & (obs > 0)).float()
    return obs * (1 - hidden), hidden


# ---------------------------------------------------------------- main
def main():
    torch.manual_seed(0)
    dev = get_device()
    print("device:", dev)
    OUT_DIR.mkdir(exist_ok=True)

    # data: corrupted only
    d = np.load(DATA_DIR / "quijote_pk_corrupted.npz")
    k = d["k"]
    logk = np.log10(k)
    Lc = np.log10(d["Pk"])  # NaN = missing
    obs = ~np.isnan(Lc)
    perm = np.random.default_rng(0).permutation(len(Lc))  # same split as the notebook
    tr, va, te = perm[:1600], perm[1600:1800], perm[1800:]

    # standardisation per bin with the observed values of the corrupted train set
    mu = np.nanmean(Lc[tr], 0)
    sd = np.nanstd(Lc[tr], 0) + 1e-6
    Z = np.nan_to_num((Lc - mu) / sd, nan=0.0)

    Z = torch.tensor(Z, dtype=torch.float32, device=dev)[:, None]  # (2000, 1, 500)
    O = torch.tensor(obs, dtype=torch.float32, device=dev)[:, None]
    Zfill = interp_fill(Z, O, logk)  # placeholder where the value is missing

    model = PkDenoiser(logk).to(dev)
    ema = make_ema(model)
    sch = make_schedule(quad_betas(T), dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-6)
    lr_sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(0.75 * EPOCHS), int(0.9 * EPOCHS)], 0.1)

    # fixed validation masks: hide 30 % of the observed bins of the val set
    g = torch.Generator().manual_seed(123)
    v_target = ((torch.rand(O[va].shape, generator=g).to(dev) < 0.3) & (O[va] > 0)).float()
    v_cond = O[va] * (1 - v_target)

    t0, step = time.time(), 0
    for ep in range(EPOCHS):
        model.train()
        idx = torch.tensor(tr, device=dev)[torch.randperm(len(tr), device=dev)]
        total = 0.0
        for i in range(0, len(idx), BATCH):
            b = idx[i:i + BATCH]
            cond_mask, target_mask = hide_some(O[b])
            loss = diffusion_loss(model, sch, Zfill[b], cond_mask, target_mask)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            update_ema(ema, model, step)
            total += loss.item() * len(b)
        lr_sched.step()
        if ep % 20 == 0 or ep == EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                val = np.mean([diffusion_loss(model, sch, Zfill[va], v_cond, v_target).item()
                               for _ in range(5)])
            print(f"epoch {ep:4d}  train {total / len(tr):.4f}  val {val:.4f}  ({time.time() - t0:.0f}s)")

    torch.save({"model": ema.state_dict(), "mu": mu, "sd": sd}, OUT_DIR / "pk_diffusion.pt")

    # reconstruction of the 2000 spectra: context = all the observed bins
    ema.eval()
    samples = []
    for s in range(N_SAMPLES):
        torch.manual_seed(1000 + s)
        out = [sample_ddpm(ema, sch, Z[i:i + 500] * O[i:i + 500], O[i:i + 500], CLIP)
               for i in range(0, len(Z), 500)]
        samples.append(torch.cat(out)[:, 0].cpu().numpy())
        print(f"sample {s + 1}/{N_SAMPLES} done")
    S = np.stack(samples) * sd + mu  # back to log10 P(k)
    recon, std = np.median(S, 0), S.std(0)
    recon[obs], std[obs] = Lc[obs], 0.0  # observed bins are kept
    np.save(OUT_DIR / "pk_diffusion_recon.npy", recon)
    np.save(OUT_DIR / "pk_diffusion_std.npy", std)

    # error on the missing bins of the test set (clean data used for evaluation only)
    L = np.log10(np.load(DATA_DIR / "quijote_pk_clean.npz")["Pk"])
    miss = ~obs[te]
    err = (recon[te] - L[te])[miss]
    print(f"test RMSE on the missing bins (log10 P): {np.sqrt((err ** 2).mean()):.4f}")
    print(f"missing bins within 2 std: {(np.abs(err) < 2 * std[te][miss]).mean():.3f}")


if __name__ == "__main__":
    main()
