"""Track 1 - BloodMNIST 64x64: GAN inpainting of corrupted cell images.

Training uses the CORRUPTED images only. Since the true content of the missing pixels is
never available, we create our own supervision from what IS observed (same idea as for P(k)):
at each step we hide an extra random block + random pixels among the OBSERVED pixels, the
generator (a small U-Net) must fill them, and
  * an L1 loss compares its output with the true observed values on those extra-hidden pixels,
  * a PatchGAN discriminator must tell the real image from the one where the extra-hidden
    region was filled by the generator (the originally missing pixels are zeroed in both,
    so the discriminator cannot cheat on the corruption pattern).
At test time the generator fills the originally missing pixels; observed pixels are kept.
Model selection: L1 on extra-hidden pixels of corrupted validation images (no clean data).

Clean images are used only for evaluation (metrics + figure).

Run:  TRACK1_DATA=/path/to/data python bloodmnist_gan.py      (QUICK=1 = fast smoke test)
Needs: torch, numpy, matplotlib, pandas, opencv-python (pip install opencv-python)
Outputs in results_gan_images/: fig_bloodmnist_samples.png, metrics CSV, training curve.
"""
import os, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import cv2
except ImportError:
    cv2 = None
    print("opencv not installed (pip install opencv-python): the inpaint baseline is skipped")

QUICK = os.environ.get("QUICK") == "1"
DATA_DIR = Path(os.environ.get("TRACK1_DATA", Path(__file__).resolve().parent.parent / "data"))
OUT = Path(__file__).resolve().parent / "results_gan_images"; OUT.mkdir(exist_ok=True)
SEED = 0
dev = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 5
BATCH, LR = 64, 2e-4
ADV_W = 0.05                       # weight of the adversarial term (L1 weight = 1)
HIDE_AREA, HIDE_PIX = (0.15, 0.25), 0.15   # extra block area range / extra random pixel fraction
CLASSES = ["basophil", "eosinophil", "erythroblast", "imm. granulocyte",
           "lymphocyte", "monocyte", "neutrophil", "platelet"]
torch.manual_seed(SEED); np.random.seed(SEED)

# ------------------------------------------------------------------ data
corr = np.load(DATA_DIR / "bloodmnist_64_corrupted_b23-27c.npz")
clean = np.load(DATA_DIR / "bloodmnist_64.npz")            # evaluation only
Xtr = torch.from_numpy(corr["train_images"]).permute(0, 3, 1, 2).contiguous()      # uint8
Mtr = torch.from_numpy(~corr["train_mask"]).unsqueeze(1)                             # bool, True = observed
Xva = torch.from_numpy(corr["val_images"]).permute(0, 3, 1, 2).contiguous()
Mva = torch.from_numpy(~corr["val_mask"]).unsqueeze(1)
Xtr, Mtr = Xtr[:3000], Mtr[:3000]
if QUICK:
    Xtr, Mtr = Xtr[:512], Mtr[:512]
    Xva, Mva = Xva[:128], Mva[:128]


def get(X, Mo, idx):
    return X[idx].to(dev).float() / 255, Mo[idx].to(dev).float()


def extra_hide(m):
    """random block + random pixels, restricted to observed pixels. m: (B,1,H,W) in {0,1}"""
    B, _, H, W = m.shape
    side = (torch.empty(B, device=dev).uniform_(*HIDE_AREA) * H * W).sqrt()
    cx = side / 2 + torch.rand(B, device=dev) * (W - side)
    cy = side / 2 + torch.rand(B, device=dev) * (H - side)
    xs = torch.arange(W, device=dev).view(1, 1, W); ys = torch.arange(H, device=dev).view(1, H, 1)
    blk = ((xs - cx.view(B, 1, 1)).abs() < side.view(B, 1, 1) / 2) & \
          ((ys - cy.view(B, 1, 1)).abs() < side.view(B, 1, 1) / 2)
    px = torch.rand(B, 1, H, W, device=dev) < HIDE_PIX
    return (blk.unsqueeze(1) | px).float() * m

# ------------------------------------------------------------------ networks
def cbr(i, o, s=1, dil=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, dil, dilation=dil), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))

class Gen(nn.Module):
    """small U-Net, input = (masked image, mask), output = RGB in [0,1]"""
    def __init__(s):
        super().__init__()
        s.e1, s.e2, s.e3, s.e4 = cbr(4, 64), cbr(64, 128, 2), cbr(128, 256, 2), cbr(256, 256, 2)
        s.mid = nn.Sequential(cbr(256, 256, 1, 2), cbr(256, 256, 1, 4))     # dilated: wider context
        s.d3, s.d2, s.d1 = cbr(512, 256), cbr(256 + 128, 128), cbr(128 + 64, 64)
        s.out = nn.Conv2d(64, 3, 1)
    def forward(s, x, m):
        up = lambda t: F.interpolate(t, scale_factor=2, mode="nearest")
        e1 = s.e1(torch.cat([x, m], 1)); e2 = s.e2(e1); e3 = s.e3(e2); e4 = s.e4(e3)
        b = s.mid(e4)
        d3 = s.d3(torch.cat([up(b), e3], 1))
        d2 = s.d2(torch.cat([up(d3), e2], 1))
        d1 = s.d1(torch.cat([up(d2), e1], 1))
        return torch.sigmoid(s.out(d1))

SN = nn.utils.spectral_norm
class Disc(nn.Module):
    """PatchGAN, input = (image, mask of the extra-hidden region)"""
    def __init__(s):
        super().__init__()
        s.net = nn.Sequential(SN(nn.Conv2d(4, 64, 4, 2, 1)), nn.LeakyReLU(0.2),
                              SN(nn.Conv2d(64, 128, 4, 2, 1)), nn.LeakyReLU(0.2),
                              SN(nn.Conv2d(128, 256, 4, 2, 1)), nn.LeakyReLU(0.2),
                              SN(nn.Conv2d(256, 1, 3, 1, 1)))
    def forward(s, x):
        return s.net(x)

G, D = Gen().to(dev), Disc().to(dev)
optG = torch.optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
optD = torch.optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()

# fixed extra-hide masks for validation (corrupted data only)
torch.manual_seed(SEED + 1)
_, mva_all = get(Xva, Mva, torch.arange(len(Xva)))
hide_va = extra_hide(mva_all).cpu()
torch.manual_seed(SEED)

# ------------------------------------------------------------------ training
hist = {"d": [], "adv": [], "rec": [], "val": []}
best_val, best_state = np.inf, None
t0 = time.time()
for ep in range(EPOCHS):
    G.train(); D.train()
    perm = torch.randperm(len(Xtr)); acc = np.zeros(3); nb = 0
    for i in range(0, len(perm) - BATCH + 1, BATCH):
        x, m = get(Xtr, Mtr, perm[i:i + BATCH])
        hide = extra_hide(m); m_in = m - hide
        g_out = G(x * m_in, m_in)
        fake = (m_in * x + (1 - m_in) * g_out) * m             # originally missing pixels stay 0
        real = x * m
        # D step
        dr, df = D(torch.cat([real, hide], 1)), D(torch.cat([fake.detach(), hide], 1))
        loss_d = 0.5 * (bce(dr, torch.ones_like(dr)) + bce(df, torch.zeros_like(df)))
        optD.zero_grad(); loss_d.backward(); optD.step()
        # G step
        df = D(torch.cat([fake, hide], 1))
        adv = bce(df, torch.ones_like(df))
        rec = (hide * (g_out - x).abs()).sum() / (3 * hide.sum()).clamp(min=1)
        loss_g = rec + ADV_W * adv
        optG.zero_grad(); loss_g.backward(); optG.step()
        acc += [loss_d.item(), adv.item(), rec.item()]; nb += 1
    # validation: L1 on the fixed extra-hidden observed pixels
    G.eval(); num = den = 0.0
    with torch.no_grad():
        for i in range(0, len(Xva), 256):
            idx = torch.arange(i, min(i + 256, len(Xva)))
            x, m = get(Xva, Mva, idx); h = hide_va[idx].to(dev); m_in = m - h
            g_out = G(x * m_in, m_in)
            num += (h * (g_out - x).abs()).sum().item(); den += 3 * h.sum().item()
    val = num / max(den, 1)
    for key, v in zip(["d", "adv", "rec"], acc / nb): hist[key].append(v)
    hist["val"].append(val)
    if val < best_val:
        best_val, best_state = val, {a: v.clone() for a, v in G.state_dict().items()}
    print(f"epoch {ep + 1}/{EPOCHS}  D {acc[0]/nb:.3f}  adv {acc[1]/nb:.3f}  "
          f"L1 {acc[2]/nb:.4f}  val L1 {val:.4f}  ({time.time() - t0:.0f}s)")
G.load_state_dict(best_state); G.eval()

# ------------------------------------------------------------------ reconstruction of the test set
Xte_c = corr["test_images"]                         # (N,64,64,3) uint8, missing = 0
Mte_miss = corr["test_mask"]                        # (N,64,64) True = missing
Xte_clean = clean["test_images"].astype(np.float32) / 255      # evaluation only
yte = corr["test_labels"].ravel()
if QUICK:
    Xte_c, Mte_miss, Xte_clean, yte = Xte_c[:64], Mte_miss[:64], Xte_clean[:64], yte[:64]
img = Xte_c.astype(np.float32) / 255

@torch.no_grad()
def gan_fill(Xc_=None, Mmiss=None):
    """fill the missing pixels of corrupted images (default: test set); observed pixels are kept"""
    Xc_ = Xte_c if Xc_ is None else Xc_
    Mmiss = Mte_miss if Mmiss is None else Mmiss
    X = torch.from_numpy(Xc_).permute(0, 3, 1, 2).contiguous()
    Mo = torch.from_numpy(~Mmiss).unsqueeze(1)
    out = []
    for i in range(0, len(X), 256):
        x, m = get(X, Mo, torch.arange(i, min(i + 256, len(X))))
        out.append((m * x + (1 - m) * G(x * m, m)).cpu())
    return torch.cat(out).permute(0, 2, 3, 1).numpy()

# baselines (no clean data): mean value of the observed training pixels, OpenCV Telea inpainting
obs_tr = corr["train_mask"] == False
chan_mean = np.array([corr["train_images"][..., c][obs_tr].mean() for c in range(3)]) / 255
rec = {}
r = img.copy(); r[Mte_miss] = chan_mean; rec["mean fill"] = r
if cv2 is not None:
    r = np.stack([cv2.inpaint(Xte_c[i], Mte_miss[i].astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
                  for i in range(len(Xte_c))]).astype(np.float32) / 255
    rec["OpenCV inpaint"] = r
rec["GAN"] = gan_fill()

# reconstruction of the 3 splits, same keys as the given files: needed for the task-level
# evaluation (config E trains the CNN on reconstructed images), see evaluation/eval_images.py
if not QUICK:
    save = {}
    for s_ in ("train", "val", "test"):
        r = (gan_fill(corr[f"{s_}_images"], corr[f"{s_}_mask"]) * 255).round().astype(np.uint8)
        r[~corr[f"{s_}_mask"]] = corr[f"{s_}_images"][~corr[f"{s_}_mask"]]
        save[f"{s_}_images"], save[f"{s_}_labels"] = r, corr[f"{s_}_labels"]
    np.savez_compressed(OUT / "bloodmnist_64_gan.npz", **save)

# ------------------------------------------------------------------ data-level metrics (missing pixels only)
rows = {}
for name, r in rec.items():
    e = r[Mte_miss] - Xte_clean[Mte_miss]
    mse = (e ** 2).mean()
    rows[name] = {"MAE (missing px)": np.abs(e).mean(), "MSE (missing px)": mse,
                  "PSNR (missing px, dB)": 10 * np.log10(1 / mse)}
metrics = pd.DataFrame(rows).T
metrics.round(5).to_csv(OUT / "metrics_missing_pixels.csv")
print(metrics.round(4))

# ------------------------------------------------------------------ figure: one test image per class
sel = [int(np.where(yte == c)[0][0]) for c in range(8) if (yte == c).any()]
rowsfig = [("clean", Xte_clean), ("corrupted", img)] + list(rec.items())
fig, axs = plt.subplots(len(rowsfig), len(sel), figsize=(1.7 * len(sel), 1.8 * len(rowsfig)))
for r_i, (name, arr) in enumerate(rowsfig):
    for c_i, j in enumerate(sel):
        ax = axs[r_i, c_i]; ax.imshow(np.clip(arr[j], 0, 1)); ax.set_xticks([]); ax.set_yticks([])
        if r_i == 0: ax.set_title(CLASSES[int(yte[j])], fontsize=7)
        if c_i == 0: ax.set_ylabel(name, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig_bloodmnist_samples.png", dpi=170); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
axs[0].plot(hist["d"], label="D loss"); axs[0].plot(hist["adv"], label="G adversarial"); axs[0].legend()
axs[1].plot(hist["rec"], label="train L1"); axs[1].plot(hist["val"], label="val L1"); axs[1].legend()
for a in axs: a.set_xlabel("epoch")
fig.tight_layout(); fig.savefig(OUT / "fig_bloodmnist_training.png", dpi=150); plt.close(fig)
print("Done ->", OUT.resolve())
