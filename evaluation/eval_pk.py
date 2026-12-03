"""Track 1 - P(k): one evaluation for every reconstruction method.

Every method (3 baselines, VAE, GAN, diffusion) goes through exactly the same
code, split, MLP and seeds, so the numbers are directly comparable. The
per-method scripts each recomputed A and B on a different machine and got
slightly different values (0.791 / 0.797 / 0.803); here there is one A and one B.

  a) data level : RMSE on log10 P(k), missing bins only, test set, vs k
  b) task level : MLP of the statement, configs A, B, C, D, E, R2 per parameter,
                  fraction of the clean performance recovered (score - B) / (A - B)

The MLP is trained with several seeds (same split) and we report mean and
std, because differences of 0.01 in R2 between two methods are within the
seed-to-seed noise of a single run.

Clean data is used here for evaluation only (and for the standardisation
statistics and configs A/B/D, as imposed by the statement). The generative
reconstructions are loaded from the files written by their own scripts.

Run:  python evaluation/eval_pk.py            (data in data/, or TRACK1_DATA=...)
Out:  results/pk_*.csv, results/pk_*.png
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score

from common import COLORS, DATA_DIR, LABELS, MUTED, RESULTS, ROOT, plt, style

SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]
EPOCHS = int(os.environ.get("MLP_EPOCHS", 300))   # 300 = statement
BATCH, LR = 64, 1e-3
PARAMS = ["Om", "Ob", "h", "ns", "s8"]
PRETTY = [r"$\Omega_m$", r"$\Omega_b$", r"$h$", r"$n_s$", r"$\sigma_8$"]
GENERATIVE = {
    "vae": ROOT / "VAE" / "pk_vae_recon.npy",
    "gan": ROOT / "GAN" / "results_gan" / "pk_recon_gan_log10.npy",
    "diffusion": ROOT / "Diffusion" / "outputs" / "pk_diffusion_recon.npy",
}
STD = {"vae": ROOT / "VAE" / "pk_vae_std.npy",
       "diffusion": ROOT / "Diffusion" / "outputs" / "pk_diffusion_std.npy"}
torch.set_num_threads(max(1, os.cpu_count() or 1))

# ------------------------------------------------------------------ data
dc = np.load(DATA_DIR / "quijote_pk_corrupted.npz")
k, theta = dc["k"], dc["params"]
Lc = np.log10(dc["Pk"])                                            # NaN = missing
L = np.log10(np.load(DATA_DIR / "quijote_pk_clean.npz")["Pk"])     # evaluation only
M = np.isnan(Lc)                                                   # True = missing

perm = np.random.default_rng(0).permutation(len(L))                # same split as every other script
tr, va, te = perm[:1600], perm[1600:1800], perm[1800:]
mu, sd = L[tr].mean(0), L[tr].std(0)                               # clean train statistics (statement)
Y = (theta - theta[tr].mean(0)) / theta[tr].std(0)


def to_input(X):
    return np.nan_to_num((X - mu) / sd, nan=0.0).astype(np.float32)


# ------------------------------------------------------------------ reconstructions
lk = np.log10(k)
recon = {
    "mean": np.where(M, np.nanmean(Lc[tr], 0), Lc),
    "knn": KNNImputer(n_neighbors=5).fit(Lc[tr]).transform(Lc),
    "interp": np.array([np.interp(lk, lk[~m], r[~m]) for r, m in zip(Lc, M)]),
}
for name, path in GENERATIVE.items():
    if not path.exists():
        print(f"!! {path} not found, {name} skipped", file=sys.stderr)
        continue
    R = np.load(path).astype(np.float64)
    # sanity: a reconstruction must keep the observed bins untouched
    assert np.allclose(R[~M], Lc[~M], atol=1e-4), f"{name}: observed bins were modified"
    recon[name] = np.where(M, R, Lc)

# ------------------------------------------------------------------ a) data level
Mt = M[te]
bands = {"all": k > 0, "k < 0.1": k < 0.1, "0.1 - 1": (k >= 0.1) & (k < 1), "k > 1": k >= 1}
rows, rmse_k = {}, {}
for name, R in recon.items():
    e2 = (R[te] - L[te]) ** 2 * Mt
    rows[LABELS[name]] = {b: np.sqrt(e2[:, sel].sum() / Mt[:, sel].sum()) for b, sel in bands.items()}
    rows[LABELS[name]]["bias"] = ((R[te] - L[te]) * Mt).sum() / Mt.sum()
    rmse_k[name] = np.sqrt(e2.sum(0) / np.maximum(Mt.sum(0), 1))
data_level = pd.DataFrame(rows).T
data_level.index.name = "method"
data_level.round(5).to_csv(RESULTS / "pk_data_level.csv")
print("\nRMSE on log10 P(k), missing bins, test set\n", data_level.round(4))

# calibration of the uncertainty given by the models that provide one
calib = {}
for name, path in STD.items():
    if name in recon and path.exists():
        s = np.load(path)[te][Mt]
        err = np.abs(recon[name][te] - L[te])[Mt]
        calib[LABELS[name]] = {"within 1 std": (err < s).mean(), "within 2 std": (err < 2 * s).mean(),
                               "median std": np.median(s), "median |error|": np.median(err)}
calib = pd.DataFrame(calib).T
calib.index.name = "method"
calib.round(4).to_csv(RESULTS / "pk_calibration.csv")
print("\ncalibration (expected 0.68 / 0.95)\n", calib.round(3))


# ------------------------------------------------------------------ b) task level
def train_mlp(X, seed):
    """MLP 500 -> 256 -> 128 -> 5, ReLU, MSE, Adam 1e-3, batch 64, 300 epochs, best epoch on val"""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(500, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 5))
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    Xtr, Ytr = torch.tensor(X[tr]), torch.tensor(Y[tr], dtype=torch.float32)
    Xva, Yva = torch.tensor(X[va]), torch.tensor(Y[va], dtype=torch.float32)
    best, state = np.inf, None
    for _ in range(EPOCHS):
        p = torch.randperm(len(Xtr))
        for i in range(0, len(p), BATCH):
            b = p[i:i + BATCH]
            opt.zero_grad()
            nn.functional.mse_loss(net(Xtr[b]), Ytr[b]).backward()
            opt.step()
        with torch.no_grad():
            v = nn.functional.mse_loss(net(Xva), Yva).item()
        if v < best:
            best, state = v, {a: t.clone() for a, t in net.state_dict().items()}
    net.load_state_dict(state)
    return net


def r2(net, X):
    with torch.no_grad():
        return r2_score(Y[te], net(torch.tensor(X[te])).numpy(), multioutput="raw_values")


Xclean, Xcorr = to_input(L), to_input(Lc)
Xrec = {n: to_input(R) for n, R in recon.items()}
runs = []                                      # one dict {config: R2 per parameter} per seed
for seed in SEEDS:
    r = {}
    netA = train_mlp(Xclean, seed)
    r["A clean->clean"] = r2(netA, Xclean)
    r["B clean->corrupted"] = r2(netA, Xcorr)
    r["C corrupted->corrupted"] = r2(train_mlp(Xcorr, seed), Xcorr)
    for n, X in Xrec.items():
        r[f"D clean->{n}"] = r2(netA, X)
        r[f"E {n}->{n}"] = r2(train_mlp(X, seed), X)
    runs.append(r)
    print(f"seed {seed}: " + "  ".join(f"{c.split()[0]}{'' if c[0] in 'ABC' else ' ' + c.split('>')[1]} "
                                       f"{v.mean():.3f}" for c, v in r.items()))

configs = list(runs[0])
S = np.array([[r[c] for c in configs] for r in runs])            # (seeds, configs, 5)
S = np.concatenate([S, S.mean(2, keepdims=True)], 2)             # + mean R2 over the 5 parameters
cols = PARAMS + ["mean"]
table = pd.DataFrame(S.mean(0), index=configs, columns=cols)
table_sd = pd.DataFrame(S.std(0), index=configs, columns=cols)
table.round(4).to_csv(RESULTS / "pk_reference_table.csv")
table_sd.round(4).to_csv(RESULTS / "pk_reference_table_std.csv")

# fraction of the clean performance recovered: (score - B) / (A - B)
iA, iB = configs.index("A clean->clean"), configs.index("B clean->corrupted")
# (ratio of the seed-averaged scores; n/a when A and B differ by less than 0.05: nothing to recover)
Sm = S.mean(0)
gap = np.where(Sm[iA] - Sm[iB] < 0.05, np.nan, Sm[iA] - Sm[iB])
keep = [c for c in configs if c[0] in "CDE"]
recovered = pd.DataFrame((Sm - Sm[iB]) / gap, index=configs, columns=cols).loc[keep]
rec = (S - S[:, [iB]]) / np.where(np.isnan(gap), np.nan, S[:, iA] - S[:, iB])[:, None]   # per seed
recovered_sd = pd.DataFrame(rec.std(0), index=configs, columns=cols).loc[keep]
recovered.round(4).to_csv(RESULTS / "pk_recovered_fraction.csv")
recovered_sd.round(4).to_csv(RESULTS / "pk_recovered_fraction_std.csv")
pd.set_option("display.width", 200)
print(f"\nR2 on the test set, mean over {len(SEEDS)} seeds\n", table.round(3))
print("\nstd over seeds\n", table_sd.round(3))
print("\nfraction of clean performance recovered\n", recovered.round(3))

# ------------------------------------------------------------------ figures
style()
names = list(recon)

# 1) data-level error as a function of k
fig, ax = plt.subplots(figsize=(8, 4.4))
edges = np.logspace(np.log10(k[0]), np.log10(k[-1]), 41)          # average in log-k bands: readable curves
centers = np.sqrt(edges[:-1] * edges[1:])
which = np.clip(np.digitize(k, edges) - 1, 0, len(centers) - 1)
for n in names:
    e2 = (recon[n][te] - L[te]) ** 2 * Mt
    num = np.bincount(which, e2.sum(0), len(centers))
    den = np.bincount(which, Mt.sum(0), len(centers))
    ok = den > 0
    y = np.sqrt(num[ok] / den[ok])
    ax.loglog(centers[ok], y, color=COLORS[n], label=LABELS[n])
ax.set(xlabel="k  [h/Mpc]", ylabel=r"RMSE on $\log_{10} P(k)$, missing bins",
       title="P(k): reconstruction error by scale (test set)")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
fig.tight_layout()
fig.savefig(RESULTS / "pk_data_level_error.png", dpi=160)
plt.close(fig)

# 2) R2 per parameter, config D and E
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, lvl, ttl in zip(axs, "DE", ["D: MLP trained on clean, tested on reconstructed",
                                    "E: MLP trained and tested on reconstructed"]):
    w = 0.8 / len(names)
    for j, n in enumerate(names):
        c = f"D clean->{n}" if lvl == "D" else f"E {n}->{n}"
        x = np.arange(5) + (j - (len(names) - 1) / 2) * w
        ax.bar(x, table.loc[c, PARAMS].clip(lower=-0.5), w * 0.86, color=COLORS[n], label=LABELS[n],
               yerr=table_sd.loc[c, PARAMS], error_kw={"lw": 0.8, "ecolor": MUTED})
    for i, p in enumerate(PARAMS):                                 # clean reference A
        a = table.loc["A clean->clean", p]
        ax.plot([i - 0.42, i + 0.42], [a, a], color="#191919", lw=1.2, ls=(0, (4, 2)))
    ax.set_xticks(np.arange(5), PRETTY)
    ax.set_title(ttl)
    ax.set_ylim(-0.5, 1.05)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel(r"$R^2$ on the test set")
axs[0].plot([], [], color="#191919", lw=1.2, ls=(0, (4, 2)), label="A (clean)")
fig.legend(*axs[0].get_legend_handles_labels(), ncol=7, loc="lower center", bbox_to_anchor=(0.5, 0.035))
fig.text(0.5, 0.008, "Dashed line: clean reference A. Bars below -0.5 are cut. Error bars: std over seeds.",
         fontsize=8, color=MUTED, ha="center")
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(RESULTS / "pk_r2_per_parameter.png", dpi=160)
plt.close(fig)

# 3) examples: the two extreme test spectra in sigma8, zoom on the large scales
order = te[np.argsort(theta[te, 4])]
show = [n for n in ["interp", "vae", "gan", "diffusion"] if n in recon]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, i in zip(axs, [order[5], order[-5]]):
    o = ~M[i]
    ax.loglog(k, 10 ** L[i], color="#191919", lw=3, alpha=0.25, label="clean (truth)")
    for n in show:
        ax.loglog(k, 10 ** recon[n][i], color=COLORS[n], lw=1.3, label=LABELS[n])
    ax.loglog(k[o], 10 ** Lc[i, o], "o", ms=3, color="#191919", label="observed bins")
    ax.set(xlim=(k[0], 0.3), xlabel="k  [h/Mpc]",
           title=rf"$\Omega_m$={theta[i, 0]:.2f}, $\sigma_8$={theta[i, 4]:.2f}  ({o.sum()} bins observed)")
    sel = k < 0.3
    ax.set_ylim(10 ** L[i, sel].min() * 0.6, 10 ** L[i, sel].max() * 1.6)
axs[0].set_ylabel(r"P(k)  [(Mpc/h)$^3$]")
fig.legend(*axs[0].get_legend_handles_labels(), ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(RESULTS / "pk_examples.png", dpi=160)
plt.close(fig)
print("\nsaved in", RESULTS)
