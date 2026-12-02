# GAN reconstruction of corrupted P(k) (Quijote) - results

*File generated automatically by `pk_gan.py` (seed 0, single run, test set = 200 simulations).*

## Method

GAIN-style conditional GAN (Yoon et al., 2018) trained **on the corrupted training spectra only**
(1600 rows, 75% of bins missing on average). The generator receives the
observed log10 P(k) (missing = 0) plus the mask and outputs a full spectrum; observed bins are always
kept and only the holes are filled. The discriminator receives the completed spectrum and a partial hint
of the mask, and predicts bin by bin which values are real and which were imputed.
Since the generator could trivially copy the observed bins, **30% of the observed
bins are additionally hidden at each step and must be recovered** (weight 10.0), which provides a
supervised signal that needs no clean data. The epoch is selected with the same masked-reconstruction loss
on corrupted validation rows. Hyperparameters were not tuned: 600 epochs, batch 64,
Adam 0.0005, hidden size 512, hint rate 0.9.
Baselines (mean, KNN, interpolation) are fitted on the corrupted training rows only.

## Reference table: $R^2$ on the test set

| method | Om | Ob | h | ns | s8 | mean |
|---|---|---|---|---|---|---|
| A clean->clean | 0.987 | 0.498 | 0.587 | 0.894 | 0.991 | 0.791 |
| B clean->corrupted | 0.292 | -0.924 | -0.810 | -0.146 | 0.396 | -0.238 |
| C corrupted->corrupted | 0.528 | -0.008 | 0.107 | 0.242 | 0.962 | 0.366 |
| D clean->mean | 0.287 | -0.898 | -0.795 | -0.142 | 0.400 | -0.229 |
| E mean->mean | 0.525 | 0.007 | 0.113 | 0.227 | 0.961 | 0.367 |
| D clean->knn | 0.732 | -0.353 | 0.149 | 0.538 | 0.990 | 0.411 |
| E knn->knn | 0.837 | 0.004 | 0.206 | 0.593 | 0.994 | 0.527 |
| D clean->interp | 0.763 | -2.633 | -0.030 | 0.349 | 0.991 | -0.112 |
| E interp->interp | 0.955 | 0.101 | 0.247 | 0.704 | 0.997 | 0.601 |
| D clean->gan | 0.651 | -0.239 | -0.012 | 0.416 | 0.989 | 0.361 |
| E gan->gan | 0.642 | 0.046 | 0.052 | 0.499 | 0.986 | 0.445 |

A = clean/clean, B = clean/corrupted, C = corrupted/corrupted, D = clean-trained MLP tested on
reconstructed data, E = MLP trained and tested on reconstructed data.

## Fraction of clean performance recovered

$(\text{score}_D - \text{score}_B) / (\text{score}_A - \text{score}_B)$, and the same with E.
Entries are n/a when A and B differ by less than 0.05 in $R^2$ (nothing to recover, the ratio is unstable).

| method | Om | Ob | h | ns | s8 | mean |
|---|---|---|---|---|---|---|
| D mean | -0.01 | 0.02 | 0.01 | 0.00 | 0.01 | 0.01 |
| E mean | 0.33 | 0.65 | 0.66 | 0.36 | 0.95 | 0.59 |
| D knn | 0.63 | 0.40 | 0.69 | 0.66 | 1.00 | 0.63 |
| E knn | 0.78 | 0.65 | 0.73 | 0.71 | 1.01 | 0.74 |
| D interp | 0.68 | -1.20 | 0.56 | 0.48 | 1.00 | 0.12 |
| E interp | 0.95 | 0.72 | 0.76 | 0.82 | 1.01 | 0.82 |
| D gan | 0.52 | 0.48 | 0.57 | 0.54 | 1.00 | 0.58 |
| E gan | 0.50 | 0.68 | 0.62 | 0.62 | 0.99 | 0.66 |

## Data-level error on the missing bins (RMSE on log10 P(k), test set)

| method | global | low k | mid k | high k |
|---|---|---|---|---|
| mean | 0.1902 | 0.2055 | 0.1954 | 0.1676 |
| knn | 0.0264 | 0.0430 | 0.0104 | 0.0113 |
| interp | 0.0307 | 0.0532 | 0.0009 | 0.0006 |
| gan | 0.0344 | 0.0513 | 0.0218 | 0.0209 |

![Examples](fig_examples.png)

![RMSE vs k](fig_rmse_vs_k.png)

![R2 per parameter](fig_r2_params.png)

![GAN training](fig_gan_training.png)

## Reading of the numbers

At the data level, the lowest global RMSE on the missing bins is obtained by **knn**
(0.0264); the GAN reaches 0.0344 against 0.0264 for the best
baseline (knn), so the GAN does not beat the
best simple baseline at this level.
At the task level (mean $R^2$ over the 5 parameters), the clean reference is A = 0.791, the corrupted
input gives B = -0.238 (clean-trained model) and C = 0.366 (corrupted-trained model).
The best reconstruction for D is **knn** (0.411) and for E is **interp** (0.601);
the GAN gets D = 0.361 and E = 0.445, i.e. it recovers 58% (D) and
66% (E) of the clean performance gap in mean $R^2$.
The two levels do not fully agree on the best method
(data level: knn, task level E: interp).
With clean data, the parameters with $R^2 > 0.5$ are: Om, h, ns, s8;
the others (Ob) are poorly constrained by P(k) alone, even before corruption.

## Caveats

Single seed and single split, so small differences between methods are within noise. The GAN is not tuned
and GAN training is known to be unstable, so the epoch picked by the validation loss matters. The
generator is stochastic: the plotted reconstruction is one sample, not a posterior mean, and it can be
plausible but wrong at bins where the data give little information (see the RMSE as a function of k).
