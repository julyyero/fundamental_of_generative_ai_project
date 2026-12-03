"""Diffusion model to inpaint the missing pixels of BloodMNIST 64x64.

Trained on the CORRUPTED training images only. During training we hide a
square block + random pixels among the observed pixels (like the real
corruption) and the model learns to reconstruct them. The block is placed
anywhere in the image, because the real block always covers the centre,
which is therefore never observed.

Output: outputs/bloodmnist_64_diffusion.npz with the same keys as the given
files ({train,val,test}_images and _labels), ready for the CNN.
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (DATA_DIR, OUT_DIR, make_schedule, TimeMLP, cosine_betas, diffusion_loss,
                    get_device, make_ema, sample_ddim, update_ema)

EPOCHS = 25
BATCH = 64
LR = 2e-4
T = 500              # diffusion steps for training
DDIM_STEPS = 50      # steps used for sampling
# SKIP_TRAIN=1: reuse outputs/bloodmnist_diffusion.pt and only do the sampling
SKIP_TRAIN = os.environ.get("SKIP_TRAIN", "0") == "1"
# images per sampling batch: 256 needs more than 8 GB of GPU memory (on an
# 8 GB card Windows then spills to system memory and sampling becomes ~20x slower)
SAMPLE_BATCH = int(os.environ.get("SAMPLE_BATCH", 256))


# ---------------------------------------------------------------- network (U-Net)
class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.n1 = nn.GroupNorm(32, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(32, cout)
        self.drop = nn.Dropout(0.1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x))) + self.t(temb)[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.n = nn.GroupNorm(32, C)
        self.qkv = nn.Conv2d(C, 3 * C, 1)
        self.o = nn.Conv2d(C, C, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, C, H * W).unbind(1)
        h = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return x + self.o(h.transpose(1, 2).reshape(B, C, H, W))


class UNet(nn.Module):
    """input: [noisy image, context image, context mask, coarse fill] -> noise.
    resolutions 64 -> 32 -> 16 -> 8, attention at 16 and 8 so that the centre
    of the big hole can use information from far away."""

    def __init__(self, ch=(64, 128, 192, 256), attn=(False, False, True, True)):
        super().__init__()
        tdim = ch[0] * 4
        self.time = nn.Sequential(TimeMLP(ch[0]), nn.Linear(ch[0], tdim), nn.SiLU())
        self.inp = nn.Conv2d(10, ch[0], 3, padding=1)
        self.down, self.down_attn, self.pool = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = ch[0]
        for i, co in enumerate(ch):
            self.down.append(nn.ModuleList([ResBlock(c, co, tdim), ResBlock(co, co, tdim)]))
            self.down_attn.append(Attention(co) if attn[i] else nn.Identity())
            last = i == len(ch) - 1
            self.pool.append(nn.Identity() if last else nn.Conv2d(co, co, 3, stride=2, padding=1))
            c = co
        self.mid1, self.mid_attn, self.mid2 = ResBlock(c, c, tdim), Attention(c), ResBlock(c, c, tdim)
        self.up, self.up_attn, self.ups = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(len(ch))):
            co = ch[i]
            self.up.append(nn.ModuleList([ResBlock(c + co, co, tdim), ResBlock(co, co, tdim)]))
            self.up_attn.append(Attention(co) if attn[i] else nn.Identity())
            self.ups.append(nn.Upsample(scale_factor=2) if i > 0 else nn.Identity())
            c = co
        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, xt, cond, cmask, t):
        temb = self.time(t)
        fill = smooth_fill(cond, cmask)
        h = self.inp(torch.cat([xt, cond, cmask, fill], 1))
        hs = []
        for (r1, r2), att, pool in zip(self.down, self.down_attn, self.pool):
            h = att(r2(r1(h, temb), temb))
            hs.append(h)
            h = pool(h)
        h = self.mid2(self.mid_attn(self.mid1(h, temb)), temb)
        for (r1, r2), att, up in zip(self.up, self.up_attn, self.ups):
            h = torch.cat([h, hs.pop()], 1)
            h = up(att(r2(r1(h, temb), temb)))
        return self.out(h)


# ---------------------------------------------------------------- masks
def smooth_fill(x, m):
    """fill the missing pixels (m = 0) with the average of the observed pixels
    around them, using bigger and bigger windows until every pixel is filled."""
    out, done = x * m, m.clone()
    for s in (3, 5, 9, 17, 33, 65):
        num = F.avg_pool2d(x * m, s, 1, s // 2, count_include_pad=False)
        den = F.avg_pool2d(m, s, 1, s // 2, count_include_pad=False)
        todo = (done == 0) & (den > 0)
        out = torch.where(todo, num / den.clamp(min=1e-6), out)
        done = done + todo.float()
    return out


def training_masks(obs):
    """hide a square block (5 to 27 % of the image, anywhere) + random pixels
    (0 to 30 %) among the observed pixels. returns (context mask, target mask)"""
    B, _, H, W = obs.shape
    hidden = torch.zeros_like(obs)
    for i in range(B):
        side = max(1, round(np.sqrt(np.random.uniform(0.05, 0.27)) * H))
        y, x = np.random.randint(0, H - side + 1), np.random.randint(0, W - side + 1)
        hidden[i, :, y:y + side, x:x + side] = 1
        hidden[i] += (torch.rand_like(obs[i]) < np.random.uniform(0, 0.3)).float()
    hidden = (hidden > 0).float() * obs
    return obs * (1 - hidden), hidden


def to_tensor(imgs, mask, dev):
    """uint8 images (N,64,64,3) -> values in [-1, 1], 0 where missing; mask (N,1,64,64), 1 = observed"""
    x = torch.tensor(imgs, dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1
    o = torch.tensor(~mask, dtype=torch.float32)[:, None]
    return (x * o).to(dev), o.to(dev)


def save_grid(clean, corr, rec, path, n=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, n, figsize=(1.6 * n, 5))
    for j in range(n):
        for r, (im, name) in enumerate([(clean, "clean"), (corr, "corrupted"), (rec, "diffusion")]):
            ax[r, j].imshow(im[j])
            ax[r, j].axis("off")
            if j == 0:
                ax[r, j].set_title(name, loc="left", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    torch.manual_seed(0)
    np.random.seed(0)
    dev = get_device()
    print("device:", dev)
    OUT_DIR.mkdir(exist_ok=True)
    ckpt = OUT_DIR / "bloodmnist_diffusion.pt"

    d = np.load(DATA_DIR / "bloodmnist_64_corrupted_b23-27c.npz")
    model = UNet().to(dev)
    sch = make_schedule(cosine_betas(T), dev)

    if not SKIP_TRAIN:
        X, O = to_tensor(d["train_images"], d["train_mask"], "cpu")
        ema = make_ema(model)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
        t0, step = time.time(), 0
        for ep in range(EPOCHS):
            model.train()
            perm = torch.randperm(len(X))
            total = 0.0
            for i in range(0, len(X), BATCH):
                b = perm[i:i + BATCH]
                x, o = X[b].to(dev), O[b].to(dev)
                if torch.rand(1).item() < 0.5:  # random horizontal flip
                    x, o = x.flip(-1), o.flip(-1)
                cond_mask, target_mask = training_masks(o)
                x0 = smooth_fill(x, o)  # placeholder where the pixel is missing
                loss = diffusion_loss(model, sch, x0, cond_mask, target_mask)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for gr in opt.param_groups:  # learning rate warm-up (1000 steps)
                    gr["lr"] = LR * min(1.0, (step + 1) / 1000)
                opt.step()
                step += 1
                update_ema(ema, model, step)
                total += loss.item() * len(b)
            print(f"epoch {ep + 1}/{EPOCHS}  loss {total / len(X):.4f}  ({time.time() - t0:.0f}s)")
            torch.save({"model": ema.state_dict()}, ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=dev)["model"])
    model.eval()

    # inpainting of the 3 splits: context = all the observed pixels
    out = {}
    for split in ("train", "val", "test"):
        imgs, mask = d[f"{split}_images"], d[f"{split}_mask"]
        recs = []
        for i in range(0, len(imgs), SAMPLE_BATCH):
            x, o = to_tensor(imgs[i:i + SAMPLE_BATCH], mask[i:i + SAMPLE_BATCH], dev)
            torch.manual_seed(i)
            r = sample_ddim(model, sch, x, o, clip=1.0, steps=DDIM_STEPS)
            recs.append(((r.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
            print(f"{split}: {min(i + SAMPLE_BATCH, len(imgs))}/{len(imgs)}", flush=True)
        rec = np.concatenate(recs)
        rec[~mask] = imgs[~mask]  # observed pixels are kept
        out[f"{split}_images"], out[f"{split}_labels"] = rec, d[f"{split}_labels"]
    np.savez_compressed(OUT_DIR / "bloodmnist_64_diffusion.npz", **out)

    # pixel error on the missing pixels (clean data used for evaluation only)
    clean = np.load(DATA_DIR / "bloodmnist_64.npz")
    for split in ("train", "val", "test"):
        m = d[f"{split}_mask"]
        e = (out[f"{split}_images"].astype(np.float32) - clean[f"{split}_images"])[m] / 255
        print(f"{split}: MAE {np.abs(e).mean():.4f}  RMSE {np.sqrt((e ** 2).mean()):.4f}")
    save_grid(clean["test_images"], d["test_images"], out["test_images"],
              OUT_DIR / "bloodmnist_diffusion_grid.png")


if __name__ == "__main__":
    main()
