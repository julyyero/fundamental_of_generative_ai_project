"""Task-level evaluation for P(k): configs A, B, D, E with the MLP of the subject.

Same split, standardisation and MLP as reference_baselines.ipynb. A, B and the
baselines are recomputed here so that every method comes from the same run.
Output: outputs/pk_reference_diffusion.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
PARAMS = ["Om", "Ob", "h", "ns", "s8"]

# ---- data and split (as in the notebook)
d = np.load(DATA_DIR / "quijote_pk_corrupted.npz")
k, Lc, theta = d["k"], np.log10(d["Pk"]), d["params"]
L = np.log10(np.load(DATA_DIR / "quijote_pk_clean.npz")["Pk"])
perm = np.random.default_rng(0).permutation(len(L))
tr, va, te = perm[:1600], perm[1600:1800], perm[1800:]
mu, sd = L[tr].mean(0), L[tr].std(0)  # imposed by the subject (clean train statistics)
Y = (theta - theta[tr].mean(0)) / theta[tr].std(0)


def to_input(X):
    return np.nan_to_num((X - mu) / sd, nan=0.0).astype(np.float32)


def train_mlp(X, Y):
    """MLP 500 -> 256 -> 128 -> 5, Adam 1e-3, batch 64, 300 epochs, best epoch on val"""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(500, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 5))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xtr, Ytr = torch.tensor(X[tr]), torch.tensor(Y[tr], dtype=torch.float32)
    Xva, Yva = torch.tensor(X[va]), torch.tensor(Y[va], dtype=torch.float32)
    best, best_state = np.inf, None
    for ep in range(300):
        p = torch.randperm(len(Xtr))
        for i in range(0, len(p), 64):
            b = p[i:i + 64]
            opt.zero_grad()
            nn.functional.mse_loss(net(Xtr[b]), Ytr[b]).backward()
            opt.step()
        with torch.no_grad():
            v = nn.functional.mse_loss(net(Xva), Yva).item()
        if v < best:
            best, best_state = v, {a: b.clone() for a, b in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net


def r2(net, X):
    with torch.no_grad():
        pred = net(torch.tensor(X[te])).numpy()
    return r2_score(Y[te], pred, multioutput="raw_values")


# ---- reconstructions: the 3 baselines + diffusion
lk = np.log10(k)
recon = {
    "mean": np.where(np.isnan(Lc), np.nanmean(Lc[tr], 0), Lc),
    "knn": KNNImputer(n_neighbors=5).fit(Lc[tr]).transform(Lc),
    "interp": np.array([np.interp(lk, lk[~np.isnan(r)], r[~np.isnan(r)]) for r in Lc]),
    "diffusion": np.load(HERE / "outputs" / "pk_diffusion_recon.npy"),
}

# ---- reference table
rows = {}
netA = train_mlp(to_input(L), Y)
rows["A clean->clean"] = r2(netA, to_input(L))
rows["B clean->corrupted"] = r2(netA, to_input(Lc))
for name, Lrec in recon.items():
    X = to_input(Lrec)
    rows[f"D clean->{name}"] = r2(netA, X)
    rows[f"E {name}->{name}"] = r2(train_mlp(X, Y), X)

table = pd.DataFrame(rows, index=PARAMS).T
table["mean"] = table[PARAMS].mean(1)
A, B = table.loc["A clean->clean"], table.loc["B clean->corrupted"]
for name in recon:  # fraction of the clean performance recovered
    table.loc[f"recovered D ({name})"] = (table.loc[f"D clean->{name}"] - B) / (A - B)
    table.loc[f"recovered E ({name})"] = (table.loc[f"E {name}->{name}"] - B) / (A - B)

pd.set_option("display.width", 200)
print(table.round(3))
table.round(4).to_csv(HERE / "outputs" / "pk_reference_diffusion.csv")
