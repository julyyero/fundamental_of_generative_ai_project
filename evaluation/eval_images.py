"""Track 1 - BloodMNIST 64x64: one evaluation for every reconstruction method.

Every method (mean fill, OpenCV inpainting, VAE, GAN, diffusion) goes through
exactly the same code, CNN and seeds.

  a) data level : pixel error on the missing pixels of the test set (all /
                  central block / scattered pixels) + visual grid
  b) task level : CNN of the statement, configs A, B, C, D, E, accuracy and
                  macro-F1, fraction of the clean performance recovered

Reconstructed images are read from the files written by each model's script:
  VAE        VAE/bloodmnist_64_vae.npz   (rebuilt from VAE/img_vae.pt if absent)
  GAN        GAN/results_gan_images/bloodmnist_64_gan.npz
  diffusion  Diffusion/outputs/bloodmnist_64_diffusion.npz
A method whose file is missing is skipped (with a warning).

Clean images are used for evaluation only (and configs A/B/D).

Run:  python evaluation/eval_images.py        (data in data/, or TRACK1_DATA=...)
Out:  results/img_*.csv, results/img_*.png
"""
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_opening
from sklearn.metrics import accuracy_score, f1_score

from common import COLORS, DATA_DIR, LABELS, MUTED, RESULTS, ROOT, plt, style

SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
EPOCHS = int(os.environ.get("CNN_EPOCHS", 15))    # 15 = statement
BATCH, LR = 128, 1e-3
SPLITS = ["train", "val", "test"]
CLASSES = ["basophil", "eosinophil", "erythroblast", "imm. granulocyte",
           "lymphocyte", "monocyte", "neutrophil", "platelet"]
FILES = {
    "vae": ROOT / "VAE" / "bloodmnist_64_vae.npz",
    "gan": ROOT / "GAN" / "results_gan_images" / "bloodmnist_64_gan.npz",
    "diffusion": ROOT / "Diffusion" / "outputs" / "bloodmnist_64_diffusion.npz",
}
torch.set_num_threads(max(1, os.cpu_count() or 1))
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
CACHE = RESULTS / "cache"          # one file per seed, so that seeds can be added later without redoing the others
CACHE.mkdir(exist_ok=True)

# ------------------------------------------------------------------ data
corr = np.load(DATA_DIR / "bloodmnist_64_corrupted_b23-27c.npz")
clean = np.load(DATA_DIR / "bloodmnist_64.npz")                    # evaluation only
Xc = {s: corr[f"{s}_images"] for s in SPLITS}                      # uint8, missing = 0
Mk = {s: corr[f"{s}_mask"] for s in SPLITS}                        # True = missing
Xclean = {s: clean[f"{s}_images"] for s in SPLITS}
y = {s: corr[f"{s}_labels"].ravel().astype(np.int64) for s in SPLITS}
print({s: Xc[s].shape for s in SPLITS}, "missing:", round(float(Mk["test"].mean()), 3))


# ------------------------------------------------------------------ reconstructions
def mean_fill():
    """every missing pixel = mean colour of the observed pixels of the corrupted train set"""
    obs = ~Mk["train"]
    m = np.array([Xc["train"][..., c][obs].mean() for c in range(3)]).round().astype(np.uint8)
    out = {}
    for s in SPLITS:
        r = Xc[s].copy()
        r[Mk[s]] = m
        out[s] = r
    return out


def opencv_inpaint():
    """classical inpainting (Telea, radius 3): propagates the border of each hole inwards"""
    return {s: np.stack([cv2.inpaint(x, m.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
                         for x, m in zip(Xc[s], Mk[s])]) for s in SPLITS}


class ImgVAE(nn.Module):
    """same architecture as VAE/vae_bloodmnist.ipynb (needed to load VAE/img_vae.pt)"""

    def __init__(self, z=256):
        super().__init__()
        def down(i, o): return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.SiLU())
        def up(i, o): return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.SiLU())
        self.enc = nn.Sequential(down(4, 32), down(32, 64), down(64, 128), down(128, 256), nn.Flatten())
        self.mu, self.logvar = nn.Linear(4096, z), nn.Linear(4096, z)
        self.fc = nn.Linear(z, 4096)
        self.dec = nn.Sequential(up(256, 128), up(128, 64), up(64, 32), up(32, 32),
                                 nn.Conv2d(32, 3, 3, 1, 1), nn.Sigmoid())
        self.log_sigma = nn.Parameter(torch.tensor(-1.0))


@torch.no_grad()
def vae_from_checkpoint(path):
    """imputation as in the notebook: observed pixels kept, missing = decoder output at z = mu"""
    vae = ImgVAE()
    vae.load_state_dict(torch.load(path, map_location="cpu"))
    vae.eval()
    out = {}
    for s in SPLITS:
        recs = []
        for i in range(0, len(Xc[s]), 512):
            x = torch.as_tensor(Xc[s][i:i + 512]).permute(0, 3, 1, 2).float() / 255.
            o = (~torch.as_tensor(Mk[s][i:i + 512])).float().unsqueeze(1)
            x = x * o
            mu = vae.mu(vae.enc(torch.cat([x, o], 1)))
            rec = x * o + vae.dec(vae.fc(mu).view(-1, 256, 4, 4)) * (1 - o)
            recs.append((rec.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8))
        out[s] = np.concatenate(recs)
    return out


recon = {"mean fill": mean_fill(), "opencv": opencv_inpaint()}
for name, path in FILES.items():
    if path.exists():
        d = np.load(path)
        recon[name] = {s: d[f"{s}_images"] for s in SPLITS}
    elif name == "vae" and (ROOT / "VAE" / "img_vae.pt").exists():
        print("VAE images rebuilt from VAE/img_vae.pt")
        recon[name] = vae_from_checkpoint(ROOT / "VAE" / "img_vae.pt")
    else:
        print(f"!! {path} not found, {name} skipped", file=sys.stderr)
for name, R in recon.items():            # sanity: same shape, observed pixels untouched
    for s in SPLITS:
        assert R[s].shape == Xc[s].shape and R[s].dtype == np.uint8, (name, s, R[s].shape, R[s].dtype)
        diff = np.abs(R[s][~Mk[s]].astype(int) - Xc[s][~Mk[s]]).max()
        assert diff <= 1, f"{name}/{s}: observed pixels were modified (max diff {diff})"
names = list(recon)

# ------------------------------------------------------------------ a) data level
Mte = Mk["test"]
# the block is the only missing region that contains a full 5x5 square
block = np.stack([binary_opening(m, structure=np.ones((5, 5))) for m in Mte])
regions = {"all missing": Mte, "block": block, "scattered": Mte & ~block}
ref = Xclean["test"].astype(np.float32) / 255
rows = {}
for name in ["corrupted"] + names:
    d = (Xc["test"] if name == "corrupted" else recon[name]["test"]).astype(np.float32) / 255 - ref
    r = {}
    for rn, reg in regions.items():
        e = d[reg]
        rmse = np.sqrt((e ** 2).mean())
        r[f"RMSE ({rn})"], r[f"MAE ({rn})"], r[f"PSNR ({rn})"] = rmse, np.abs(e).mean(), 20 * np.log10(1 / rmse)
    rows["Corrupted (zeros)" if name == "corrupted" else LABELS[name]] = r
data_level = pd.DataFrame(rows).T
data_level.index.name = "method"
data_level.round(4).to_csv(RESULTS / "img_data_level.csv")
pd.set_option("display.width", 220)
print("\npixel error on the missing pixels of the test set ([0,1] scale)\n",
      data_level[[c for c in data_level if "RMSE" in c or "MAE (all" in c or "PSNR (all" in c]].round(4))
print("share of missing pixels in the block:", round(float(block.sum() / Mte.sum()), 3))


# ------------------------------------------------------------------ b) task level
def make_cnn():
    """3 x [Conv 3x3 -> ReLU -> MaxPool 2] with 32, 64, 128 channels, then Linear(128*8*8 -> 8)"""
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(128 * 8 * 8, 8)).to(dev)


def img_t(X):
    return torch.as_tensor(X).to(dev).permute(0, 3, 1, 2).float() / 255.


@torch.no_grad()
def predict(net, X, bs=512):
    net.eval()
    return torch.cat([net(img_t(X[i:i + bs])) for i in range(0, len(X), bs)]).cpu()


def train_cnn(X, seed):
    """cross-entropy, Adam 1e-3, batch 128, 15 epochs, best epoch on validation (loss)"""
    torch.manual_seed(seed)
    net = make_cnn()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    ytr, yva = torch.as_tensor(y["train"]).to(dev), torch.as_tensor(y["val"])
    best, state = np.inf, None
    for ep in range(EPOCHS):
        net.train()
        p = np.random.default_rng(1000 * seed + ep).permutation(len(X["train"]))
        for i in range(0, len(p), BATCH):
            b = np.sort(p[i:i + BATCH])
            opt.zero_grad()
            F.cross_entropy(net(img_t(X["train"][b])), ytr[b]).backward()
            opt.step()
        v = F.cross_entropy(predict(net, X["val"]), yva).item()
        if v < best:
            best, state = v, {a: t.clone() for a, t in net.state_dict().items()}
    net.load_state_dict(state)
    return net


def scores(net, X):
    pred = predict(net, X).argmax(1).numpy()
    return ([accuracy_score(y["test"], pred), f1_score(y["test"], pred, average="macro")],
            f1_score(y["test"], pred, average=None, labels=range(8)))


def run_seed(seed):
    """all configs for one seed. Returns {config: ([accuracy, macro-F1], F1 per class)}"""
    path = CACHE / f"img_seed{seed}_ep{EPOCHS}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    def put(key, net_fn, Xtest):
        if key not in res:
            a, b = scores(net_fn(), Xtest)
            res[key] = [list(map(float, a)), list(map(float, b))]
            path.write_text(json.dumps(res, indent=1))
    netA = []
    def clean_net():                      # trained once, reused for A, B and every D
        if not netA:
            netA.append(train_cnn(Xclean, seed))
        return netA[0]
    put("A clean->clean", clean_net, Xclean["test"])
    put("B clean->corrupted", clean_net, Xc["test"])
    put("C corrupted->corrupted", lambda: train_cnn(Xc, seed), Xc["test"])
    for n in names:
        put(f"D clean->{n}", clean_net, recon[n]["test"])
        put(f"E {n}->{n}", lambda: train_cnn(recon[n], seed), recon[n]["test"])
    order = ["A clean->clean", "B clean->corrupted", "C corrupted->corrupted"] + \
            [c for n in names for c in (f"D clean->{n}", f"E {n}->{n}")]
    return {c: res[c] for c in order}


runs, runs_cls = [], []
for seed in SEEDS:
    res = run_seed(seed)
    r, rc = {c: v[0] for c, v in res.items()}, {c: v[1] for c, v in res.items()}
    runs.append(r)
    runs_cls.append(rc)
    print(f"seed {seed}: " + "  ".join(f"{c.split()[0]}{'' if c[0] in 'ABC' else ' ' + c.split('>')[1]} "
                                       f"{v[0]:.3f}" for c, v in r.items()), flush=True)

configs = list(runs[0])
cols = ["accuracy", "macro-F1"]
S = np.array([[r[c] for c in configs] for r in runs])            # (seeds, configs, 2)
table = pd.DataFrame(S.mean(0), index=configs, columns=cols)
table_sd = pd.DataFrame(S.std(0), index=configs, columns=cols)
table.round(4).to_csv(RESULTS / "img_reference_table.csv")
table_sd.round(4).to_csv(RESULTS / "img_reference_table_std.csv")
iA, iB = configs.index("A clean->clean"), configs.index("B clean->corrupted")
# fraction of the clean performance recovered: (score - B) / (A - B), on the seed-averaged scores
Sm = S.mean(0)
keep = [c for c in configs if c[0] in "CDE"]
recovered = pd.DataFrame((Sm - Sm[iB]) / (Sm[iA] - Sm[iB]), index=configs, columns=cols).loc[keep]
rec = (S - S[:, [iB]]) / (S[:, iA] - S[:, iB])[:, None]                                  # per seed
recovered_sd = pd.DataFrame(rec.std(0), index=configs, columns=cols).loc[keep]
recovered.round(4).to_csv(RESULTS / "img_recovered_fraction.csv")
recovered_sd.round(4).to_csv(RESULTS / "img_recovered_fraction_std.csv")
per_class = pd.DataFrame(np.array([[rc[c] for c in configs] for rc in runs_cls]).mean(0),
                         index=configs, columns=CLASSES)
per_class.round(4).to_csv(RESULTS / "img_f1_per_class.csv")
print(f"\ntest scores, mean over {len(SEEDS)} seeds\n", table.round(4))
print("\nstd over seeds\n", table_sd.round(4))
print("\nfraction of clean performance recovered\n", recovered.round(3))
print("\nF1 per class\n", per_class.round(3))

# ------------------------------------------------------------------ figures
style()

# 1) visual grid: one test image per class
sel = [int(np.where(y["test"] == c)[0][0]) for c in range(8)]
rows_fig = [("Clean", Xclean["test"]), ("Corrupted", Xc["test"])] + [(LABELS[n], recon[n]["test"]) for n in names]
fig, axs = plt.subplots(len(rows_fig), 8, figsize=(12.8, 1.62 * len(rows_fig)))
for r_i, (lab, arr) in enumerate(rows_fig):
    for c_i, j in enumerate(sel):
        ax = axs[r_i, c_i]
        ax.imshow(arr[j])
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if r_i == 0:
            ax.set_title(CLASSES[c_i], fontsize=9, fontweight="normal", loc="center")
        if c_i == 0:
            ax.set_ylabel(lab, fontsize=9, rotation=0, ha="right", va="center", labelpad=6)
fig.tight_layout(pad=0.4, w_pad=0.3, h_pad=0.3)
fig.savefig(RESULTS / "img_grid.png", dpi=150)
plt.close(fig)

# 2) task level: accuracy in D and E, with the references A, B, C
fig, axs = plt.subplots(1, 2, figsize=(11, 0.55 * len(names) + 1.9), sharex=True)
refs = [("A: clean / clean", "A clean->clean", "-"),
        ("C: corrupted / corrupted", "C corrupted->corrupted", (0, (4, 2))),
        ("B: clean / corrupted", "B clean->corrupted", (0, (1, 2)))]
for ax, lvl, ttl in zip(axs, "DE", ["D: CNN trained on clean, tested on reconstructed",
                                    "E: CNN trained and tested on reconstructed"]):
    for j, n in enumerate(names):
        c = f"D clean->{n}" if lvl == "D" else f"E {n}->{n}"
        v, e = table.loc[c, "accuracy"], table_sd.loc[c, "accuracy"]
        ax.barh(j, v, 0.62, color=COLORS[n], xerr=e, error_kw={"lw": 0.8, "ecolor": MUTED})
        ax.text(v + e + 0.012, j, f"{v:.3f}", va="center", fontsize=9)
    for lab, c, ls in refs:
        ax.axvline(table.loc[c, "accuracy"], color="#191919", lw=1.1, ls=ls, label=lab)
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.08), xlabel="accuracy on the test set", title=ttl)
    ax.grid(axis="y", visible=False)
fig.legend(*axs[0].get_legend_handles_labels(), ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(RESULTS / "img_task_level.png", dpi=160)
plt.close(fig)
print("\nsaved in", RESULTS)
