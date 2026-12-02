"""Code shared by the two diffusion models (P(k) and BloodMNIST).

Idea (CSDI, Tashiro et al. 2021): we only have corrupted data, so during
training we hide some of the OBSERVED values and train the model to
reconstruct them from the other observed values. The loss only uses values
that we really know.
"""
import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple GPU
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- noise schedules
def quad_betas(T, beta_start=1e-4, beta_end=0.2):
    """schedule used in CSDI (good with few steps), used for P(k)"""
    return torch.linspace(beta_start ** 0.5, beta_end ** 0.5, T) ** 2


def cosine_betas(T, s=0.008):
    """cosine schedule (Nichol & Dhariwal 2021), used for the images"""
    x = torch.linspace(0, T, T + 1)
    abar = torch.cos((x / T + s) / (1 + s) * math.pi / 2) ** 2
    abar = abar / abar[0]
    return (1 - abar[1:] / abar[:-1]).clamp(max=0.999)


def make_schedule(betas, device):
    betas = betas.float().to(device)
    alphas = 1 - betas
    return {"T": len(betas), "betas": betas, "alphas": alphas,
            "abar": torch.cumprod(alphas, 0)}  # abar = alpha bar


# ---------------------------------------------------------------- time embedding
class TimeMLP(nn.Module):
    """sinusoidal embedding of the diffusion step t, followed by a small MLP"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * freqs[None]
        return self.net(torch.cat([a.sin(), a.cos()], dim=1))


# ---------------------------------------------------------------- EMA of the weights
def make_ema(model):
    ema = copy.deepcopy(model)
    ema.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema, model, step, decay=0.999):
    d = min(decay, (1 + step) / (10 + step))  # smaller decay at the start
    for e, p in zip(ema.state_dict().values(), model.state_dict().values()):
        if e.dtype.is_floating_point:
            e.mul_(d).add_(p, alpha=1 - d)
        else:
            e.copy_(p)


# ---------------------------------------------------------------- training loss
def diffusion_loss(model, sch, x0, cond_mask, target_mask):
    """x0: data, with a placeholder (simple interpolation) where the true value is missing
    cond_mask: 1 = observed value given to the model as context
    target_mask: 1 = observed value hidden from the model, used in the loss

    All the non-context values are noised, like at inference time where all
    the missing values are generated together. But the loss is only computed
    on the target values (placeholders are never used in the loss)."""
    t = torch.randint(0, sch["T"], (x0.shape[0],), device=x0.device)
    abar = sch["abar"][t].view(-1, *[1] * (x0.dim() - 1))
    noise = torch.randn_like(x0)
    xt = (abar.sqrt() * x0 + (1 - abar).sqrt() * noise) * (1 - cond_mask)
    pred = model(xt, x0 * cond_mask, cond_mask, t)
    err = (pred - noise) ** 2 * target_mask
    return err.sum() / target_mask.expand_as(err).sum().clamp(min=1)


# ---------------------------------------------------------------- sampling
# cond = observed values (0 elsewhere), mask = 1 where observed.
# The observed values are kept, the missing ones are generated.
# The predicted x0 is clipped at each step, otherwise the errors of the
# very noisy first steps get amplified.

@torch.no_grad()
def sample_ddpm(model, sch, cond, mask, clip):
    x = torch.randn_like(cond) * (1 - mask)
    for i in reversed(range(sch["T"])):
        t = torch.full((cond.shape[0],), i, device=cond.device)
        eps = model(x, cond, mask, t)
        a, ab, b = sch["alphas"][i], sch["abar"][i], sch["betas"][i]
        x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-clip, clip)
        if i > 0:  # sample x_{t-1} from q(x_{t-1} | x_t, x0)
            ab_prev = sch["abar"][i - 1]
            mean = ab_prev.sqrt() * b / (1 - ab) * x0 + a.sqrt() * (1 - ab_prev) / (1 - ab) * x
            std = ((1 - ab_prev) / (1 - ab) * b).sqrt()
            x = mean + std * torch.randn_like(x)
        else:
            x = x0
        x = x * (1 - mask)
    return cond * mask + x * (1 - mask)


@torch.no_grad()
def sample_ddim(model, sch, cond, mask, clip, steps):
    """deterministic DDIM (Song et al. 2021): only `steps` steps instead of T"""
    x = torch.randn_like(cond) * (1 - mask)
    ts = np.linspace(sch["T"] - 1, 0, steps).round().astype(int)
    for j, i in enumerate(ts):
        t = torch.full((cond.shape[0],), int(i), device=cond.device)
        eps = model(x, cond, mask, t)
        ab = sch["abar"][i]
        x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-clip, clip)
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
        if j + 1 < len(ts):
            ab_next = sch["abar"][ts[j + 1]]
            x = ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * eps
        else:
            x = x0
        x = x * (1 - mask)
    return cond * mask + x * (1 - mask)
