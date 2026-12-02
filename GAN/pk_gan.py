"""Track 1 - Quijote P(k): GAN reconstruction of corrupted spectra.

Method: GAIN (Yoon et al. 2018, Generative Adversarial Imputation Nets) with an
added masked-reconstruction term.
  * The generator G sees the spectrum with missing bins at 0 + the observation mask,
    and outputs a full spectrum; observed bins are always kept, G only fills the holes.
  * The discriminator D sees the completed spectrum + a partial hint of the mask and
    must guess, bin by bin, which values are real (observed) and which were imputed.
  * Because only ~25% of the bins are observed and G could trivially copy them, we also
    hide a random 30% of the observed bins from G at each step and ask G to recover them
    (loss on those bins only). This gives G a real supervised signal on corrupted data.

Rule respected: the GAN is trained on the CORRUPTED data only (train rows), model
selection uses a masked-reconstruction loss on corrupted validation rows. Clean data is
used only for the downstream configs A/B/D (as imposed by the statement) and for
evaluation.

Run:  TRACK1_DATA=/path/to/data python pk_gan.py      (QUICK=1 for a fast smoke test)
Outputs (folder results_gan/): figures, CSV tables, RESULTS_GAN.md, reconstruction .npy
"""
import os, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score

# ------------------------------------------------------------------ config
QUICK = os.environ.get("QUICK") == "1"
DATA_DIR = Path(os.environ.get("TRACK1_DATA", r"C:\Users\charl\OneDrive\Bureau\ESILV\A4\Fundementals of GenAI\Project\main\data"))
OUT = Path("results_gan"); OUT.mkdir(exist_ok=True)
SEED = 0
dev = "cuda" if torch.cuda.is_available() else "cpu"
PARAMS = ["Om", "Ob", "h", "ns", "s8"]

MLP_EPOCHS, MLP_BATCH, MLP_LR = (5 if QUICK else 300), 64, 1e-3     # imposed by the statement
GAN_EPOCHS = 5 if QUICK else 600
GAN_BATCH, GAN_LR, GAN_HID = 64, 5e-4, 512
ALPHA = 10.0       # weight of the masked-reconstruction term
EXTRA_HIDE = 0.3   # fraction of observed bins additionally hidden from G during training
HINT_RATE = 0.9    # GAIN hint probability
NOISE = 0.1        # std of the noise injected in the missing bins of G's input

torch.manual_seed(SEED); np.random.seed(SEED)

# ------------------------------------------------------------------ data
dc = np.load(DATA_DIR / "quijote_pk_corrupted.npz")
k, Pc, theta = dc["k"], dc["Pk"], dc["params"]
Pclean = np.load(DATA_DIR / "quijote_pk_clean.npz")["Pk"]
L, Lc, M = np.log10(Pclean), np.log10(Pc), np.isnan(Pc)     # M: True = missing

perm = np.random.default_rng(SEED).permutation(len(L))      # same split as the baselines script
tr, va, te = perm[:1600], perm[1600:1800], perm[1800:]

# downstream-MLP standardisation: clean TRAIN statistics (statement)
mu, sd = L[tr].mean(0), L[tr].std(0)
tmu, tsd = theta[tr].mean(0), theta[tr].std(0)
Y = (theta - tmu) / tsd
to_input = lambda X: np.nan_to_num((X - mu) / sd, nan=0.0).astype(np.float32)

# ------------------------------------------------------------------ downstream MLP
def mlp_train(Xtr, Ytr, Xva, Yva):
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(500, 256), nn.ReLU(), nn.Linear(256, 128),
                        nn.ReLU(), nn.Linear(128, 5)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=MLP_LR)
    f = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    Xtr, Ytr, Xva, Yva = f(Xtr), f(Ytr), f(Xva), f(Yva)
    best, state = np.inf, None
    for _ in range(MLP_EPOCHS):
        net.train(); p = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(p), MLP_BATCH):
            b = p[i:i + MLP_BATCH]; opt.zero_grad()
            nn.functional.mse_loss(net(Xtr[b]), Ytr[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(net(Xva), Yva).item()
        if v < best:
            best, state = v, {a: b.clone() for a, b in net.state_dict().items()}
    net.load_state_dict(state)
    return net


def mlp_r2(net, X, Yt):
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(X, device=dev)).cpu().numpy()
    return r2_score(Yt, pred, multioutput="raw_values")

# ------------------------------------------------------------------ baselines (fit on corrupted train rows only)
def mean_imp(Lc, idx):
    return np.where(np.isnan(Lc), np.nanmean(Lc[idx], axis=0), Lc)

def knn_imp(Lc, idx):
    return KNNImputer(n_neighbors=5).fit(Lc[idx]).transform(Lc)

def interp_imp(Lc, idx=None):
    lk, out = np.log10(k), Lc.copy()
    for i in range(len(Lc)):
        o = ~np.isnan(Lc[i]); out[i] = np.interp(lk, lk[o], Lc[i, o])
    return out

recon = {"mean": mean_imp(Lc, tr), "knn": knn_imp(Lc, tr), "interp": interp_imp(Lc)}

# ------------------------------------------------------------------ GAN (GAIN + masked reconstruction)
class Gen(nn.Module):
    def __init__(s, d=500, h=GAN_HID):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(2 * d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))
    def forward(s, x, m):
        return s.net(torch.cat([x, m], 1))

class Disc(nn.Module):
    def __init__(s, d=500, h=GAN_HID):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(2 * d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                              nn.Linear(h, d), nn.Sigmoid())
    def forward(s, x, hint):
        return s.net(torch.cat([x, hint], 1))

# GAN standardisation: statistics of the OBSERVED corrupted train values (no clean data)
gmu, gsd = np.nanmean(Lc[tr], axis=0), np.nanstd(Lc[tr], axis=0)
Z = np.nan_to_num((Lc - gmu) / gsd).astype(np.float32)     # standardised, missing = 0
Mo = (~M).astype(np.float32)                                # 1 = observed
T = lambda a: torch.tensor(a, device=dev)
Ztr, Mtr, Zva, Mva = T(Z[tr]), T(Mo[tr]), T(Z[va]), T(Mo[va])


def complete(g, x, m_in):
    """G output with observed (visible) bins kept as they are"""
    xt = m_in * x + (1 - m_in) * NOISE * torch.randn_like(x)
    out = g(xt, m_in)
    return m_in * x + (1 - m_in) * out, out


g, d = Gen().to(dev), Disc().to(dev)
optG = torch.optim.Adam(g.parameters(), lr=GAN_LR, betas=(0.5, 0.999))
optD = torch.optim.Adam(d.parameters(), lr=GAN_LR, betas=(0.5, 0.999))
eps = 1e-8

# fixed validation masks (corrupted data only): hide part of the observed bins, measure recovery
gen_va = torch.Generator(device="cpu").manual_seed(SEED)
hide_va = ((torch.rand(Mva.shape, generator=gen_va) < EXTRA_HIDE).float().to(dev)) * Mva
m_in_va = Mva - hide_va

hist = {"d": [], "g_adv": [], "rec": [], "val": []}
best_val, best_g = np.inf, None
t0 = time.time()
for ep in range(GAN_EPOCHS):
    p = torch.randperm(len(Ztr), device=dev); acc = np.zeros(3); nb = 0
    for i in range(0, len(p), GAN_BATCH):
        b = p[i:i + GAN_BATCH]; x, m = Ztr[b], Mtr[b]
        hide = (torch.rand_like(m) < EXTRA_HIDE).float() * m      # observed bins hidden from G
        m_in = m - hide                                           # what G is allowed to see
        hint = (torch.rand_like(m) < HINT_RATE).float() * m_in

        # --- D step: which bins of the completed vector are real (m_in=1) vs imputed (m_in=0)?
        xhat, _ = complete(g, x, m_in)
        dp = d(xhat.detach(), hint)
        loss_d = -(m_in * torch.log(dp + eps) + (1 - m_in) * torch.log(1 - dp + eps)).mean()
        optD.zero_grad(); loss_d.backward(); optD.step()

        # --- G step: fool D on imputed bins + recover the hidden observed bins
        xhat, out = complete(g, x, m_in)
        dp = d(xhat, hint)
        loss_adv = -((1 - m_in) * torch.log(dp + eps)).mean()
        rec = (hide * (out - x) ** 2).sum() / hide.sum().clamp(min=1)
        loss_g = loss_adv + ALPHA * rec
        optG.zero_grad(); loss_g.backward(); optG.step()
        acc += [loss_d.item(), loss_adv.item(), rec.item()]; nb += 1

    g.eval()
    with torch.no_grad():
        _, out = complete(g, Zva, m_in_va)
        val = ((hide_va * (out - Zva) ** 2).sum() / hide_va.sum()).item()
    g.train()
    for key, v in zip(["d", "g_adv", "rec"], acc / nb): hist[key].append(v)
    hist["val"].append(val)
    if val < best_val:
        best_val, best_g = val, {a: v.clone() for a, v in g.state_dict().items()}
    if (ep + 1) % 50 == 0 or ep == 0:
        print(f"GAN epoch {ep + 1}/{GAN_EPOCHS}  D {acc[0]/nb:.3f}  G_adv {acc[1]/nb:.3f}  "
              f"rec {acc[2]/nb:.4f}  val_rec {val:.4f}  ({time.time() - t0:.0f}s)")

g.load_state_dict(best_g); g.eval()
torch.manual_seed(SEED)
with torch.no_grad():
    xhat, _ = complete(g, T(Z), T(Mo))
recon["gan"] = xhat.cpu().numpy() * gsd + gmu               # back to log10 P(k)
assert not np.isnan(recon["gan"]).any()
np.save(OUT / "pk_recon_gan_log10.npy", recon["gan"].astype(np.float32))

# ------------------------------------------------------------------ reference table (A-E)
Xclean, Xcorr = to_input(L), to_input(Lc)
rows = {}
netA = mlp_train(Xclean[tr], Y[tr], Xclean[va], Y[va])
rows["A clean->clean"] = mlp_r2(netA, Xclean[te], Y[te])
rows["B clean->corrupted"] = mlp_r2(netA, Xcorr[te], Y[te])
netC = mlp_train(Xcorr[tr], Y[tr], Xcorr[va], Y[va])
rows["C corrupted->corrupted"] = mlp_r2(netC, Xcorr[te], Y[te])
for name, Lrec in recon.items():
    Xr = to_input(Lrec)
    rows[f"D clean->{name}"] = mlp_r2(netA, Xr[te], Y[te])
    netE = mlp_train(Xr[tr], Y[tr], Xr[va], Y[va])
    rows[f"E {name}->{name}"] = mlp_r2(netE, Xr[te], Y[te])
    print(name, "D", rows[f"D clean->{name}"].round(3), "E", rows[f"E {name}->{name}"].round(3))

table = pd.DataFrame(rows, index=PARAMS).T
table["mean"] = table.mean(1)
A_, B_ = table.loc["A clean->clean"].values, table.loc["B clean->corrupted"].values

def recovered(D_, thr=0.05):
    den = A_ - B_
    return np.where(np.abs(den) < thr, np.nan, (D_ - B_) / den)   # n/a if A ~ B (nothing to recover)

rec_rows = {}
for name in recon:
    for lvl, tag in [("D", f"D clean->{name}"), ("E", f"E {name}->{name}")]:
        rec_rows[f"{lvl} {name}"] = recovered(table.loc[tag].values)
rec_table = pd.DataFrame(rec_rows, index=PARAMS + ["mean"]).T
table.round(4).to_csv(OUT / "reference_table_r2.csv")
rec_table.round(4).to_csv(OUT / "recovered_fraction.csv")

# ------------------------------------------------------------------ data-level error (missing bins only)
Mt = M[te]; thirds = np.array_split(np.arange(500), 3)
lvl_rows, rmse_k = {}, {}
for name, Lrec in recon.items():
    e2 = (Lrec[te] - L[te]) ** 2 * Mt
    rmse_k[name] = np.sqrt(e2.sum(0) / np.maximum(Mt.sum(0), 1))
    lvl_rows[name] = [np.sqrt(e2.sum() / Mt.sum())] + \
        [np.sqrt(e2[:, s].sum() / max(Mt[:, s].sum(), 1)) for s in thirds]
rmse_table = pd.DataFrame(lvl_rows, index=["global", "low k", "mid k", "high k"]).T
rmse_table.round(5).to_csv(OUT / "rmse_missing_bins.csv")
print(rmse_table.round(4))

# ------------------------------------------------------------------ figures
COL = {"mean": "tab:gray", "knn": "tab:green", "interp": "tab:blue", "gan": "tab:red"}

fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for ax, i in zip(axs.ravel(), te[:4]):
    ax.loglog(k, 10 ** L[i], color="black", lw=2, alpha=.35, label="clean")
    ax.loglog(k, 10 ** recon["interp"][i], "--", color=COL["interp"], lw=1, label="interpolation")
    ax.loglog(k, 10 ** recon["gan"][i], color=COL["gan"], lw=1.2, label="GAN")
    ax.loglog(k, 10 ** Lc[i], ".", color="black", ms=3, label="observed")
    ax.set_title(f"Om={theta[i,0]:.2f}, s8={theta[i,4]:.2f}", fontsize=9)
for ax in axs[1]: ax.set_xlabel("k [h/Mpc]")
for ax in axs[:, 0]: ax.set_ylabel(r"P(k) [(Mpc/h)$^3$]")
axs[0, 0].legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "fig_examples.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
for name in recon: ax.semilogx(k, rmse_k[name], color=COL[name], label=name)
ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"RMSE on $\log_{10}P(k)$, missing bins"); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "fig_rmse_vs_k.png", dpi=150); plt.close(fig)

sel = ["A clean->clean", "B clean->corrupted", "C corrupted->corrupted",
       "D clean->gan", "E gan->gan", "E interp->interp"]
fig, ax = plt.subplots(figsize=(10, 4)); w = 0.8 / len(sel); xs = np.arange(6)
for j, s in enumerate(sel):
    ax.bar(xs + j * w, table.loc[s, PARAMS + ["mean"]].values, w, label=s)
ax.set_xticks(xs + 0.4 - w / 2); ax.set_xticklabels(PARAMS + ["mean"]); ax.set_ylabel(r"$R^2$ (test)")
ax.axhline(0, color="k", lw=.5); ax.legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(OUT / "fig_r2_params.png", dpi=150); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
axs[0].plot(hist["d"], label="D loss"); axs[0].plot(hist["g_adv"], label="G adversarial loss")
axs[0].set_xlabel("epoch"); axs[0].legend()
axs[1].plot(hist["rec"], label="train"); axs[1].plot(hist["val"], label="validation")
axs[1].set_yscale("log"); axs[1].set_xlabel("epoch")
axs[1].set_ylabel("masked reconstruction MSE (standardised)"); axs[1].legend()
fig.tight_layout(); fig.savefig(OUT / "fig_gan_training.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ results markdown (numbers computed, nothing hand-written)
def md_table(df, fmt="{:.3f}"):
    cols = ["method"] + list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, r in df.iterrows():
        out.append("| " + " | ".join([str(idx)] + ["n/a" if pd.isna(v) else fmt.format(v) for v in r.values]) + " |")
    return "\n".join(out)

glob = rmse_table["global"].to_dict()
best_data = min(glob, key=glob.get)
Em = {n: table.loc[f"E {n}->{n}", "mean"] for n in recon}
Dm = {n: table.loc[f"D clean->{n}", "mean"] for n in recon}
best_E, best_D = max(Em, key=Em.get), max(Dm, key=Dm.get)
base_best_data = min([n for n in recon if n != "gan"], key=glob.get)
Amean, Bmean, Cmean = table.loc["A clean->clean", "mean"], table.loc["B clean->corrupted", "mean"], \
    table.loc["C corrupted->corrupted", "mean"]
good = [p for p in PARAMS if table.loc["A clean->clean", p] > 0.5]
poor = [p for p in PARAMS if p not in good]
frac_D = rec_table.loc["D gan", "mean"]; frac_E = rec_table.loc["E gan", "mean"]
fmtf = lambda v: "n/a" if pd.isna(v) else f"{100 * v:.0f}%"

md = f"""# GAN reconstruction of corrupted P(k) (Quijote) - results

*File generated automatically by `pk_gan.py` (seed {SEED}, single run, test set = 200 simulations).*

## Method

GAIN-style conditional GAN (Yoon et al., 2018) trained **on the corrupted training spectra only**
({len(tr)} rows, {int(100 * M.mean())}% of bins missing on average). The generator receives the
observed log10 P(k) (missing = 0) plus the mask and outputs a full spectrum; observed bins are always
kept and only the holes are filled. The discriminator receives the completed spectrum and a partial hint
of the mask, and predicts bin by bin which values are real and which were imputed.
Since the generator could trivially copy the observed bins, **{int(100 * EXTRA_HIDE)}% of the observed
bins are additionally hidden at each step and must be recovered** (weight {ALPHA}), which provides a
supervised signal that needs no clean data. The epoch is selected with the same masked-reconstruction loss
on corrupted validation rows. Hyperparameters were not tuned: {GAN_EPOCHS} epochs, batch {GAN_BATCH},
Adam {GAN_LR}, hidden size {GAN_HID}, hint rate {HINT_RATE}.
Baselines (mean, KNN, interpolation) are fitted on the corrupted training rows only.

## Reference table: $R^2$ on the test set

{md_table(table)}

A = clean/clean, B = clean/corrupted, C = corrupted/corrupted, D = clean-trained MLP tested on
reconstructed data, E = MLP trained and tested on reconstructed data.

## Fraction of clean performance recovered

$(\\text{{score}}_D - \\text{{score}}_B) / (\\text{{score}}_A - \\text{{score}}_B)$, and the same with E.
Entries are n/a when A and B differ by less than 0.05 in $R^2$ (nothing to recover, the ratio is unstable).

{md_table(rec_table, "{:.2f}")}

## Data-level error on the missing bins (RMSE on log10 P(k), test set)

{md_table(rmse_table, "{:.4f}")}

![Examples](fig_examples.png)

![RMSE vs k](fig_rmse_vs_k.png)

![R2 per parameter](fig_r2_params.png)

![GAN training](fig_gan_training.png)

## Reading of the numbers

At the data level, the lowest global RMSE on the missing bins is obtained by **{best_data}**
({glob[best_data]:.4f}); the GAN reaches {glob['gan']:.4f} against {glob[base_best_data]:.4f} for the best
baseline ({base_best_data}), so the GAN {"does" if glob['gan'] < glob[base_best_data] else "does not"} beat the
best simple baseline at this level.
At the task level (mean $R^2$ over the 5 parameters), the clean reference is A = {Amean:.3f}, the corrupted
input gives B = {Bmean:.3f} (clean-trained model) and C = {Cmean:.3f} (corrupted-trained model).
The best reconstruction for D is **{best_D}** ({Dm[best_D]:.3f}) and for E is **{best_E}** ({Em[best_E]:.3f});
the GAN gets D = {Dm['gan']:.3f} and E = {Em['gan']:.3f}, i.e. it recovers {fmtf(frac_D)} (D) and
{fmtf(frac_E)} (E) of the clean performance gap in mean $R^2$.
The two levels {"agree" if best_data == best_E else "do not fully agree"} on the best method
(data level: {best_data}, task level E: {best_E}).
With clean data, the parameters with $R^2 > 0.5$ are: {", ".join(good) if good else "none"};
the others ({", ".join(poor) if poor else "none"}) are poorly constrained by P(k) alone, even before corruption.

## Caveats

Single seed and single split, so small differences between methods are within noise. The GAN is not tuned
and GAN training is known to be unstable, so the epoch picked by the validation loss matters. The
generator is stochastic: the plotted reconstruction is one sample, not a posterior mean, and it can be
plausible but wrong at bins where the data give little information (see the RMSE as a function of k).
"""
(OUT / "RESULTS_GAN.md").write_text(md, encoding="utf-8")
print("Done ->", OUT.resolve())
