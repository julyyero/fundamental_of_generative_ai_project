"""Task-level evaluation for BloodMNIST: configs A, B, C, D, E with the CNN.

Same CNN, seed and best-epoch criterion as VAE/vae_bloodmnist.ipynb, so the
rows can be compared with the VAE table. A, B and C are recomputed here.
Output: outputs/img_reference_diffusion.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from common import DATA_DIR, OUT_DIR, get_device

SEED = 0
dev = get_device()
SPLITS = ["train", "val", "test"]

corr = np.load(DATA_DIR / "bloodmnist_64_corrupted_b23-27c.npz")
clean = np.load(DATA_DIR / "bloodmnist_64.npz")
diff = np.load(OUT_DIR / "bloodmnist_64_diffusion.npz")
Xc = {s: corr[f"{s}_images"] for s in SPLITS}
Xclean = {s: clean[f"{s}_images"] for s in SPLITS}
Xdiff = {s: diff[f"{s}_images"] for s in SPLITS}
y = {s: corr[f"{s}_labels"].ravel().astype(np.int64) for s in SPLITS}


def make_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(128 * 8 * 8, 8)).to(dev)


def img_t(X):
    return torch.as_tensor(X, device=dev).permute(0, 3, 1, 2).float() / 255.


@torch.no_grad()
def predict(net, X, bs=1024):
    net.eval()
    return torch.cat([net(img_t(X[i:i + bs])) for i in range(0, len(X), bs)])


def train_cnn(X, epochs=15, batch=128, lr=1e-3):
    """15 epochs, Adam 1e-3, best epoch on the validation cross-entropy"""
    torch.manual_seed(SEED)
    net = make_cnn()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ytr, yva = torch.as_tensor(y["train"], device=dev), torch.as_tensor(y["val"], device=dev)
    best, best_state = np.inf, None
    for ep in range(epochs):
        net.train()
        p = np.random.default_rng(SEED + ep).permutation(len(X["train"]))
        for i in range(0, len(p), batch):
            b = p[i:i + batch]
            opt.zero_grad()
            F.cross_entropy(net(img_t(X["train"][b])), ytr[b]).backward()
            opt.step()
        v = F.cross_entropy(predict(net, X["val"]), yva).item()
        if v < best:
            best, best_state = v, {a: t.clone() for a, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net


def scores(net, X):
    pred = predict(net, X).argmax(1).cpu().numpy()
    return {"accuracy": accuracy_score(y["test"], pred),
            "macro-F1": f1_score(y["test"], pred, average="macro")}


rows = {}
netA = train_cnn(Xclean)
rows["A clean->clean"] = scores(netA, Xclean["test"])
rows["B clean->corrupted"] = scores(netA, Xc["test"])
rows["C corrupted->corrupted"] = scores(train_cnn(Xc), Xc["test"])
rows["D clean->diffusion"] = scores(netA, Xdiff["test"])
rows["E diffusion->diffusion"] = scores(train_cnn(Xdiff), Xdiff["test"])

table = pd.DataFrame(rows).T
A, B = table.loc["A clean->clean"], table.loc["B clean->corrupted"]
for c in ["C corrupted->corrupted", "D clean->diffusion", "E diffusion->diffusion"]:
    table.loc[f"recovered {c[0]}"] = (table.loc[c] - B) / (A - B)
print(table.round(4))
table.round(4).to_csv(OUT_DIR / "img_reference_diffusion.csv")
