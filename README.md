# Reconstructing corrupted data with generative models

Project for *Introduction to Generative AI*, Track 1 ([subject](track1_corrupted_data.pdf)).

We fill in the missing parts of two corrupted datasets with a VAE, a GAN and a diffusion model, compare them with simple baselines, and measure how much of the clean performance of a downstream model is recovered.

| Dataset | Corruption | Downstream task |
|---|---|---|
| Quijote matter power spectra P(k): 2,000 spectra, 500 bins | 350 to 400 bins removed per spectrum (75 % missing) | MLP predicting 5 cosmological parameters, R² |
| BloodMNIST 64×64: 17,092 blood-cell images, 8 classes | central square block + random pixels (50 % missing) | CNN classifier, accuracy and macro-F1 |

Rule of the track: generative models are trained on the corrupted data only. Clean data is used for evaluation only.

> **Status of this report.** The P(k) half is complete for every method. On BloodMNIST, every method has its data-level evaluation, but the task-level configurations D and E have only been run for the VAE. The cells marked *pending* below are produced by `evaluation/eval_images.py`, which is written and tested but has not been run on the real data yet. Numbers in this version come from each model's own run (see [Limitations](#limitations)).

## Summary

| | P(k) | BloodMNIST |
|---|---|---|
| Best reconstruction, data level | Diffusion (RMSE 0.013 on log₁₀ P, against 0.026 for the best baseline) | VAE (RMSE 0.083 on missing pixels, against 0.133 for OpenCV inpainting) |
| Best reconstruction, task level | Diffusion (82 % of the clean performance recovered in D, 85 % in E) | VAE: 72 % in D, 90 % in E. GAN and diffusion pending |
| Do generative models beat the baselines? | Diffusion and VAE yes, GAN no | VAE and GAN yes at the data level, diffusion no (sharp but not pixel-accurate) |
| Is reconstruction worth it? | Yes: mean R² goes from 0.37 (train on corrupted) to 0.61 | Marginal so far: accuracy goes from 0.839 (train on corrupted) to 0.857 |

The diffusion model is the best model on the power spectra at both levels. On the images the VAE is the best so far, and the ranking depends on the metric: the blurry VAE wins on pixel error while the diffusion model produces the most realistic cells.

## Repository layout

```
reference_baselines.ipynb   P(k): reference table A/B/C and the three baselines (D, E)
VAE/                        vae_pk.ipynb, vae_bloodmnist.ipynb + results
GAN/                        pk_gan.py, bloodmnist_gan.py + results_gan/, results_gan_images/
Diffusion/                  diffusion_pk.py, diffusion_images.py, common.py + outputs/
evaluation/                 eval_pk.py, eval_images.py: every method through the same evaluation
data/                       the .npz files of the subject (not versioned)
```

## How the models are trained without clean data

A generative model normally learns from complete samples. Here no sample is complete, so all three models rely on the same idea: hide a part of what *is* observed, ask the model to predict it, and compute the loss only on values that are really known. The model never sees a value we do not have, and never needs one. At inference the context is everything observed and the model fills the truly missing part. Observed values are always kept as they are.

Model selection follows the same logic: a fixed set of observed validation values is hidden, and the epoch with the lowest error on them is kept. No clean value is involved before the evaluation stage.

| | P(k) | BloodMNIST |
|---|---|---|
| VAE | MLP encoder on (values, mask), latent size 16. Reconstruction term on observed bins only, 10 to 30 % of them hidden from the encoder. Learned noise level σ instead of a hand-tuned β. Imputation with the decoder at z = μ. | Convolutional VAE on (RGB, mask), latent size 256. Same masked likelihood, plus an extra square (16 to 32 px, anywhere) and 5 to 15 % of pixels hidden from the encoder. |
| GAN | GAIN (Yoon et al., 2018): the generator completes the spectrum, the discriminator guesses bin by bin which values are real, with a partial hint of the mask. 30 % of the observed bins are hidden and must be recovered (weight 10). | U-Net generator and PatchGAN discriminator. An extra block and random pixels are hidden; L1 loss on them plus an adversarial term (weight 0.05). |
| Diffusion | CSDI (Tashiro et al., 2021): conditional denoiser with dilated 1D convolutions along k. 10 to 90 % of the observed bins become the target, the rest is the context. 100 steps, median of 10 samples. | U-Net with attention, 500 training steps, DDIM sampling in 50 steps. Training masks imitate the real corruption (block + random pixels). |

Three choices deserve a justification.

*The block is hidden anywhere, not at the centre.* The real block always covers the centre of the image: the central 4×4 pixels are observed in only 6.5 % of the training images (`VAE/img_observation_frequency.png`). A model trained to reproduce what it sees would never learn what a cell centre looks like. Hiding blocks at random positions teaches the network to fill a hole from its surroundings wherever the answer can be checked, and convolutions transfer this to the centre.

*Extra masking is necessary, not optional.* Without it the VAE reaches a validation RMSE of 0.039 on hidden bins against 0.024 with it: reproducing the visible bins is a different task from predicting the invisible ones.

*The diffusion model noises everything that is not context.* The first version only noised the target bins. At inference 75 % of the spectrum is missing, so the model received far more noise than it had ever seen and the sampling diverged (RMSE 0.70). Noising all non-context values during training, with a linear interpolation as placeholder where the truth is unknown (never used in the loss), fixed it.

Baselines: per-bin mean, KNN (5 neighbours) and linear interpolation in log k for P(k); mean colour and OpenCV inpainting (Telea) for the images. All are fitted on corrupted training data only.

## Results on P(k)

### Data level

RMSE on log₁₀ P(k), missing bins of the 200 test spectra.

| Method | RMSE |
|---|---|
| Mean | 0.190 |
| KNN | 0.026 |
| Interpolation | 0.031 |
| GAN | 0.034 |
| VAE | 0.017 |
| Diffusion | **0.013** |

The error depends strongly on the scale. At small scales (k > 0.1) the spectrum is smooth and densely sampled, and interpolation is almost exact (RMSE below 0.001 for k > 1), better than any generative model. At large scales (k < 0.1) there are few bins, they are noisy, and interpolation has nothing to hold on to: its RMSE there is 0.18, against 0.13 for KNN and 0.07 for the diffusion model. The generative models win overall because they learn the family of possible spectra and use the whole observed spectrum to guess the large scales.

![RMSE as a function of k, baselines and GAN](GAN/results_gan/fig_rmse_vs_k.png)

### Task level

Mean R² over the five parameters on the test set. A = train and test on clean, B = train on clean and test on corrupted, C = train and test on corrupted, D = train on clean and test on reconstructed, E = train and test on reconstructed. Recovered = (score − B) / (A − B).

| Method | D | Recovered (D) | E | Recovered (E) |
|---|---|---|---|---|
| Mean | −0.229 | 1 % | 0.367 | 59 % |
| KNN | 0.411 | 63 % | 0.527 | 74 % |
| Interpolation | −0.112 | 12 % | 0.601 | 82 % |
| GAN | 0.361 | 58 % | 0.445 | 66 % |
| VAE | 0.491 | 71 % | 0.507 | 73 % |
| Diffusion | **0.584** | **82 %** | **0.615** | **85 %** |

References: A = 0.79, B = −0.24, C = 0.37. Each generative model was evaluated in its own run, where A ranged from 0.791 to 0.803 and B from −0.238 to −0.393; the recovered fractions use the A and B of the same run.

R² per parameter in configuration E:

| | Ωm | Ωb | h | ns | σ8 |
|---|---|---|---|---|---|
| A (clean) | 0.987 | 0.498 | 0.587 | 0.894 | 0.991 |
| C (corrupted) | 0.528 | −0.008 | 0.107 | 0.242 | 0.962 |
| Interpolation | 0.955 | 0.101 | 0.247 | 0.704 | 0.997 |
| VAE | 0.815 | 0.000 | 0.195 | 0.531 | 0.994 |
| GAN | 0.642 | 0.046 | 0.052 | 0.499 | 0.986 |
| Diffusion | 0.954 | 0.087 | 0.316 | 0.720 | 0.996 |

![R² per parameter, baselines and GAN](GAN/results_gan/fig_r2_params.png)

## Results on BloodMNIST

### Data level

Error on the missing pixels of the test set, pixel values in [0, 1].

| Method | MAE | RMSE | PSNR (dB) |
|---|---|---|---|
| Mean fill | 0.172 | 0.232 | 12.7 |
| OpenCV inpaint | 0.069 | 0.133 | 17.5 |
| Diffusion | 0.076 | 0.148 | 16.6 |
| GAN | 0.060 | 0.100 | 20.0 |
| VAE | **0.048** | **0.083** | **21.7** |

The two halves of the corruption are very different problems. For the VAE the RMSE is 0.043 on the scattered pixels and 0.109 inside the block: an isolated pixel has neighbours, the centre of a 32×32 hole does not.

The pixel metrics reward blur. The VAE and the GAN fill the block with a smooth average of the plausible contents, which is never far from the truth. The diffusion model commits to one sharp, realistic completion; when its nucleus has the wrong shape it is penalised twice (where it drew one and where the real one was), so it ranks below OpenCV on RMSE while looking by far the most natural.

VAE: ![VAE grid](VAE/img_vae_grid.png)

Baselines and GAN: ![GAN grid](GAN/results_gan_images/fig_bloodmnist_samples.png)

Diffusion: ![Diffusion grid](Diffusion/outputs/bloodmnist_diffusion_grid.png)

### Task level

| Configuration | Accuracy | Macro-F1 | Recovered (accuracy) |
|---|---|---|---|
| A clean → clean | 0.948 | 0.944 | |
| B clean → corrupted | 0.066 | 0.033 | |
| C corrupted → corrupted | 0.839 | 0.820 | 88 % |
| D clean → VAE | 0.702 | 0.656 | 72 % |
| E VAE → VAE | 0.857 | 0.837 | 90 % |
| D, E mean fill | *pending* | | |
| D, E OpenCV inpaint | *pending* | | |
| D, E GAN | *pending* | | |
| D, E diffusion | *pending* | | |

## Answers to the key questions

**Which method performs best, and do the two levels agree?**
On P(k) the diffusion model is first at both levels. Below it the two levels disagree: KNN has a lower RMSE than interpolation (0.026 against 0.031) but interpolation gives the better MLP in E (0.60 against 0.53), while in D interpolation collapses (−0.11). A global RMSE hides where the error is. Interpolation is nearly exact on most bins and badly wrong on a few large-scale bins; a model trained on clean spectra has never seen such values and extrapolates wildly (R² of −2.6 on Ωb), while a model retrained on interpolated spectra learns to ignore them. On the images the pixel error ranks VAE, GAN, OpenCV, diffusion; the task-level ranking is pending.

**Do generative models beat the simple baselines?**
On P(k), the diffusion model and the VAE do; the GAN does not, at either level. On the images the VAE and the GAN beat both baselines on pixel error.

**Is reconstruction more useful for the tabular data or for the images?**
For the tabular data. Training directly on corrupted spectra (C) recovers 59 % of the clean performance and reconstruction lifts this to 85 %. On the images, training on corrupted images already recovers 88 %, and the VAE adds two points. An MLP has no notion of neighbouring bins: with different bins missing in each spectrum, every input arrives with a different set of zeroed features and the network has to learn each combination. Reconstruction puts the data back in a fixed format. A CNN is built for spatial redundancy, and half of the pixels of a cell image are enough to recognise most classes. The information also differs: a spectrum is a smooth curve governed by five parameters, so the missing bins are almost determined by the observed ones, whereas the centre of a cell is new information that no model can deduce from the border.

**Which cosmological parameters can be recovered?**
σ8 always (R² above 0.96 even on corrupted data): it sets the overall amplitude, which any handful of bins gives. Ωm is recovered by a good reconstruction (0.95 with diffusion or interpolation, against 0.53 on corrupted data): it controls the shape and the turnover at large scales. ns is partly recovered (0.72 for 0.89 on clean data). Ωb and h are not (0.09 and 0.32), but they are poorly constrained by P(k) even on clean data (0.50 and 0.59): their signature is small oscillations and subtle shape changes, exactly what a reconstruction smooths out.

**What are the risks of reconstructed data?**
A reconstruction is a guess that looks like a measurement. The diffusion grid shows cells whose nucleus was redrawn with a different number of lobes, which is precisely the feature that separates blood-cell classes: the image is realistic and wrong, and nothing in it says which pixels were invented. A classifier trained on such images can learn the habits of the generative model instead of biology. Blurry reconstructions are at least visibly unreliable. The uncertainty the models report is too small: the true value falls within two standard deviations for 81 % of the bins with the diffusion model and 36 % with the VAE, where 95 % is expected. Finally, a reconstruction can only reproduce what the training distribution contains, so a rare cell or an unusual cosmology is pulled towards the average.

## Conclusion

For the power spectra the diffusion model is the best method: lowest error on the missing bins, 82 to 85 % of the clean performance recovered, and the only method that works well both with a model trained on clean data (D) and with a retrained one (E). If the downstream model can be retrained, plain interpolation is almost as good (82 %) for no training cost. The GAN is the weakest generative model and does not justify its instability.

For the images the VAE is the best method evaluated end to end, but the gain over training on the corrupted images is small. The conclusion on GAN and diffusion at the task level is pending.

## Limitations

- Each model was evaluated by its own script on a different machine, and the MLP training is not deterministic across machines: A varies from 0.791 to 0.803 and B from −0.238 to −0.393. Differences of 0.01 to 0.02 in R² between methods are within this noise. `evaluation/eval_pk.py` puts every method through one run with several seeds.
- Single split and 200 test spectra.
- The image GAN was trained on the first 3,000 training images for 5 epochs, the VAE on all 11,959 images for 40 epochs and the diffusion model for 25. The GAN is at a disadvantage.
- Hyperparameters were tuned lightly (VAE) or not at all (GAN).

## Reproduce

```bash
pip install -r requirements.txt
# put the .npz files of the subject in data/ (or set TRACK1_DATA=/path/to/data)

jupyter nbconvert --execute --inplace reference_baselines.ipynb VAE/vae_pk.ipynb VAE/vae_bloodmnist.ipynb
python GAN/pk_gan.py
python GAN/bloodmnist_gan.py
python Diffusion/diffusion_pk.py
python Diffusion/diffusion_images.py        # about 2.5 h on an Apple GPU

python evaluation/eval_pk.py                # every P(k) method, same MLP and seeds -> results/
python evaluation/eval_images.py            # every image method, same CNN and seeds -> results/
```

## References

- Villaescusa-Navarro et al. (2020), *The Quijote simulations*, ApJS 250, 2.
- Yang et al. (2023), *MedMNIST v2*, Scientific Data 10, 41. Original images: Acevedo et al. (2020), Data in Brief 30, 105474.
- Yoon, Jordon and van der Schaar (2018), *GAIN: Missing Data Imputation using Generative Adversarial Nets*, ICML.
- Tashiro et al. (2021), *CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation*, NeurIPS.
- Song, Meng and Ermon (2021), *Denoising Diffusion Implicit Models*, ICLR.
- Rybkin, Daniilidis and Levine (2021), *Simple and Effective VAE Training with Calibrated Decoders*, ICML.
