# Diffusion model

Reconstruction of the missing values with a diffusion model, trained on the
corrupted data only, for P(k) and BloodMNIST.

## Method

We never have clean samples, so we can't train a normal DDPM. We follow the
idea of CSDI (Tashiro et al., 2021):

- during training, we hide part of the **observed** values (target) and give
  the other observed values to the model (context);
- the model learns to denoise, and the loss is only computed on the target,
  so only on values we really know;
- at inference, the context is all the observed values and the model
  generates the missing ones.

Problem we had: in our first version only the target was noised. At inference
75 % of P(k) is missing, so the model sees much more noise than in training,
and the sampling diverged (RMSE 0.70 vs 0.03 for interpolation). We fixed it
by noising all the non-context values during training (with a simple
interpolation as placeholder where the true value is unknown, never used in
the loss). We also give this interpolation as input to the model.
We also had to use a less extreme noise schedule and clip the predicted x0.

**P(k)** (`diffusion_pk.py`): log10 P(k) standardised with the corrupted train
set, 1D network inspired by DiffWave (dilated convolutions along k),
100 steps, 400 epochs, 10 samples per spectrum (we keep the median, the std
gives an uncertainty). Same split as `reference_baselines.ipynb`.

**Images** (`diffusion_images.py`): U-Net with attention, 500 steps, 25 epochs.
Training masks look like the real corruption (square block + random pixels).
The real block always covers the centre, so we place our block anywhere in
the image. Sampling with DDIM in 50 steps (Song et al., 2021) to make it
faster (17 000 images: about 2.5 h on a Mac; on an NVIDIA GPU with 8 GB use
`SAMPLE_BATCH=64`, about 25 min of training + 20 min of sampling).

## Run

Data in `data/` at the root of the repo. Settings are at the top of each script.

```bash
python Diffusion/diffusion_pk.py
python Diffusion/diffusion_images.py   # SAMPLE_BATCH=64 on an 8 GB GPU, SKIP_TRAIN=1 to only sample
python Diffusion/eval_pk_reference.py   # configs A, B, D, E for P(k)
python Diffusion/eval_images_diffusion.py   # configs A to E for the images (CNN)
```

In `outputs/`: `pk_diffusion_recon.npy` (reconstructed log10 P(k)),
<<<<<<< HEAD
`pk_diffusion_std.npy`, `pk_reference_diffusion.csv`, `bloodmnist_diffusion_grid.png`.
The reconstructed images (`bloodmnist_64_diffusion.npz`, about 170 MB) are too big for GitHub.

`images_train.log` is the run used in the final report (NVIDIA GPU), `images_train_mac.log` the first run (Apple GPU).
=======
`pk_diffusion_std.npy`, `pk_reference_diffusion.csv`, `img_reference_diffusion.csv`,
`bloodmnist_diffusion_grid.png`.
The reconstructed images (`bloodmnist_64_diffusion.npz`, 166 MB) are too big for GitHub.
>>>>>>> dbe64870e0c23f50fe27f36e697299400d1b664f

## Results

The numbers below come from this folder's own scripts. The final, unified numbers
(every method, same MLP / CNN, several seeds) are in the main [README](../README.md) and in `results/`.

**P(k), data level** (RMSE on log10 P(k), missing bins of the test set)

| method | all | k < 0.1 | 0.1 – 1 | k > 1 |
|---|---|---|---|---|
| mean | 0.190 | 0.293 | 0.194 | 0.183 |
| KNN | 0.026 | 0.131 | 0.019 | 0.011 |
| interpolation | 0.031 | 0.177 | 0.007 | 0.0008 |
| diffusion | 0.013 | 0.071 | 0.006 | 0.0025 |

Diffusion is the best overall, mostly at large scales (small k) where the
spectrum is noisy. At small scales the spectrum is smooth and interpolation
is better. Only 81 % of the true values are within 2 std (95 % expected), so
the uncertainty is a bit too small.

**P(k), task level** (mean R² of the MLP, recovered = (score − B) / (A − B))

| method | D | recovered D | E | recovered E |
|---|---|---|---|---|
| mean | −0.392 | 0 % | 0.367 | 64 % |
| KNN | 0.417 | 68 % | 0.509 | 76 % |
| interpolation | 0.079 | 40 % | 0.598 | 83 % |
| diffusion | 0.584 | 82 % | 0.615 | 85 % |

A = 0.797, B = −0.393 (recomputed here, a bit different from
`pk_reference_table.csv` because the MLP training is not deterministic).
σ8 and Ωm are well recovered, Ωb and h are bad, but they are already bad on
clean data.

**BloodMNIST, data level** (missing pixels of the test set, scale [0, 1])

| method | MAE | RMSE |
|---|---|---|
| mean value | 0.181 | 0.227 |
| local average (blurry) | 0.065 | 0.130 |
| diffusion | 0.076 | 0.148 |

The diffusion images are sharp and realistic, but the pixel error favours
blurry images, so the local average wins on this metric. In the grid we can
see some wrong but plausible reconstructions (nucleus removed, lobes moved),
<<<<<<< HEAD
which is a risk for medical use. The CNN evaluation (configs D and E) is done by
`evaluation/eval_images.py`, see the main README.
=======
which is a risk for medical use.

**BloodMNIST, task level** (`eval_images_diffusion.py`, same CNN, seed and
best-epoch rule as `VAE/vae_bloodmnist.ipynb`, recovered = (score − B) / (A − B))

| config | accuracy | macro-F1 | recovered (accuracy) |
|---|---|---|---|
| A clean → clean | 0.948 | 0.946 | |
| B clean → corrupted | 0.083 | 0.049 | |
| C corrupted → corrupted | 0.829 | 0.809 | 86 % |
| D clean → diffusion | 0.669 | 0.629 | 68 % |
| E diffusion → diffusion | 0.826 | 0.804 | 86 % |

The reconstruction helps a lot when the CNN is trained on clean images (D: 0.67
against 0.08 on corrupted images), but when the CNN is retrained (E) it brings
nothing compared to training directly on the corrupted images (C). The CNN
already copes well with 50 % missing pixels, and the invented details of the
diffusion model do not add information about the class. B and C are a bit
different from the VAE run (0.066 / 0.839) because training on the Apple GPU
is not fully deterministic.
>>>>>>> dbe64870e0c23f50fe27f36e697299400d1b664f
