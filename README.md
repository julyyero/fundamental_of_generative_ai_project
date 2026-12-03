# Reconstructing corrupted data with generative models

Project for *Introduction to Generative AI*, Track 1 ([subject](track1_corrupted_data.pdf)).

**Authors:** Julie Yerolymos, Franck FONDJA, Charles LEONELLI-WENDLING (ESILV A4)

We fill in the missing parts of two corrupted datasets with a VAE, a GAN and a diffusion model, compare them with simple baselines, and measure how much of the clean performance of a downstream model is recovered.

| Dataset | Corruption | Downstream task |
|---|---|---|
| Quijote matter power spectra P(k): 2,000 spectra, 500 bins | 350 to 400 bins removed per spectrum (75 % missing) | MLP predicting 5 cosmological parameters, R² |
| BloodMNIST 64×64: 17,092 blood-cell images, 8 classes | square block + random pixels (49 % missing) | CNN classifier, accuracy and macro-F1 |

Rule of the track: generative models are trained on the corrupted data only. Clean data is used for evaluation only.

Every number in this report comes from a single evaluation run per dataset (`evaluation/eval_pk.py`, `evaluation/eval_images.py`): every method goes through the same split, the same downstream model and the same seeds (5 for P(k), 3 for the images). Tables give the mean over seeds; the standard deviations are in `results/*_std.csv`.

## Summary

| | P(k) | BloodMNIST |
|---|---|---|
| Best reconstruction, data level | Diffusion (RMSE 0.013 on log₁₀ P, against 0.026 for the best baseline, KNN) | VAE (RMSE 0.083 on missing pixels, against 0.133 for OpenCV inpainting) |
| Best reconstruction, task level | Diffusion: 83 % of the clean performance recovered in D, 86 % in E | D: diffusion, VAE, GAN and OpenCV within 2 points (66 to 69 %). E: OpenCV inpainting (93 %) |
| Do the two levels agree? | At the top, yes. Below it, no: KNN beats interpolation on RMSE, interpolation beats KNN in E | No. VAE best on pixels, OpenCV best in E, diffusion last in E |
| Do generative models beat the baselines? | Diffusion yes, at both levels. VAE in D but not in E. GAN no (worse than KNN everywhere) | On pixel error VAE and GAN yes. At the task level, no |
| Is reconstruction worth it? | Yes: mean R² goes from 0.362 (train on corrupted) to 0.624 | Barely: accuracy goes from 0.835 (train on corrupted) to 0.888 with OpenCV, and the generative models add at most 0.022 |

The diffusion model is the best method on the power spectra at both levels of evaluation. On the images no generative model is a clear winner: the VAE has the lowest pixel error, but a classifier retrained on OpenCV-inpainted images is the most accurate, and the diffusion model, whose completions are the most realistic, gives the worst retrained classifier, below training on the corrupted images directly.

## Repository layout

```
reference_baselines.ipynb   P(k): reference table A/B/C and the three baselines (first version)
VAE/                        vae_pk.ipynb, vae_bloodmnist.ipynb + results
GAN/                        pk_gan.py, bloodmnist_gan.py + results_gan/, results_gan_images/
Diffusion/                  diffusion_pk.py, diffusion_images.py, common.py + outputs/
evaluation/                 eval_pk.py, eval_images.py: every method through the same evaluation
results/                    CSV tables and figures written by the two evaluation scripts
data/                       the .npz files of the subject (not versioned)
```

## How the models are trained without clean data

A generative model normally learns from complete samples. Here no sample is complete, so all three models rely on the same idea: hide a part of what *is* observed, ask the model to predict it, and compute the loss only on values that are really known. The model never sees a value we do not have, and never needs one. At inference the context is everything observed and the model fills the truly missing part. Observed values are always kept as they are (the evaluation scripts check it).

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

RMSE on log₁₀ P(k), missing bins of the 200 test spectra, overall and by range of scales (`results/pk_data_level.csv`).

| Method | All | k < 0.1 | 0.1 ≤ k < 1 | k ≥ 1 |
|---|---|---|---|---|
| Mean | 0.190 | 0.293 | 0.194 | 0.183 |
| KNN | 0.026 | 0.131 | 0.019 | 0.011 |
| Interpolation | 0.031 | 0.177 | 0.007 | **0.001** |
| GAN | 0.034 | 0.152 | 0.025 | 0.021 |
| VAE | 0.017 | 0.084 | 0.013 | 0.007 |
| Diffusion | **0.013** | **0.071** | **0.006** | 0.002 |

The error depends strongly on the scale. At small scales (k ≥ 1) the spectrum is smooth and densely sampled, and interpolation is almost exact (RMSE 0.0008), better than any generative model. At large scales (k < 0.1) there are few bins, they are noisy, and interpolation has nothing to hold on to: its RMSE there is 0.177, against 0.131 for KNN and 0.071 for the diffusion model. The generative models win overall because they learn the family of possible spectra and use the whole observed spectrum to guess the large scales.

![RMSE as a function of k](results/pk_data_level_error.png)

![Two test spectra and their reconstructions](results/pk_examples.png)

### Task level

Mean R² over the five parameters on the test set, mean over 5 seeds (± standard deviation over seeds). A = train and test on clean, B = train on clean and test on corrupted, C = train and test on corrupted, D = train on clean and test on reconstructed, E = train and test on reconstructed. Recovered = (score − B) / (A − B).

References: A = 0.794 ± 0.008, B = −0.385 ± 0.034, C = 0.362 ± 0.010 (63 % recovered).

| Method | D | Recovered (D) | E | Recovered (E) |
|---|---|---|---|---|
| Mean | −0.377 ± 0.026 | 1 % | 0.362 ± 0.009 | 63 % |
| KNN | 0.416 ± 0.006 | 68 % | 0.508 ± 0.005 | 76 % |
| Interpolation | −0.008 ± 0.023 | 32 % | 0.595 ± 0.006 | 83 % |
| GAN | 0.366 ± 0.016 | 64 % | 0.452 ± 0.008 | 71 % |
| VAE | 0.479 ± 0.014 | 73 % | 0.500 ± 0.010 | 75 % |
| Diffusion | **0.598 ± 0.014** | **83 %** | **0.624 ± 0.004** | **86 %** |

Mean filling gives the same result as no reconstruction at all: after standardisation with the clean training statistics, the per-bin mean of the corrupted data is almost zero, which is the value given to missing bins in B and C.

R² per parameter in configuration E (`results/pk_reference_table.csv`):

| | Ωm | Ωb | h | ns | σ8 |
|---|---|---|---|---|---|
| A (clean) | 0.985 | 0.541 | 0.568 | 0.881 | 0.995 |
| C (corrupted) | 0.529 | −0.014 | 0.085 | 0.243 | 0.966 |
| KNN | 0.819 | −0.004 | 0.164 | 0.565 | 0.994 |
| Interpolation | 0.952 | 0.083 | 0.254 | 0.694 | 0.995 |
| GAN | 0.649 | 0.049 | 0.092 | 0.485 | 0.988 |
| VAE | 0.807 | −0.007 | 0.185 | 0.523 | 0.993 |
| Diffusion | 0.952 | 0.132 | 0.301 | 0.741 | 0.995 |

![R² per parameter, configurations D and E](results/pk_r2_per_parameter.png)

## Results on BloodMNIST

### Data level

Error on the missing pixels of the test set, pixel values in [0, 1] (`results/img_data_level.csv`). The block is the missing region that contains a full 5×5 square; the scattered pixels are the rest. Each holds about half of the missing pixels.

| Method | MAE | RMSE | PSNR (dB) | RMSE, block | RMSE, scattered |
|---|---|---|---|---|---|
| Mean fill | 0.172 | 0.232 | 12.7 | 0.276 | 0.178 |
| OpenCV inpaint | 0.069 | 0.133 | 17.5 | 0.183 | 0.045 |
| Diffusion | 0.076 | 0.148 | 16.6 | 0.208 | **0.028** |
| GAN | 0.060 | 0.100 | 20.0 | 0.135 | 0.045 |
| VAE | **0.048** | **0.083** | **21.7** | **0.109** | 0.043 |

The two halves of the corruption are very different problems. An isolated pixel has neighbours, the centre of a large hole does not: for the VAE the RMSE is 0.043 on the scattered pixels and 0.109 inside the block.

The pixel metrics reward blur. The VAE and the GAN fill the block with a smooth average of the plausible contents, which is never far from the truth. The diffusion model commits to one sharp, realistic completion; when its nucleus has the wrong shape it is penalised twice (where it drew one and where the real one was). It is the best method on the scattered pixels (RMSE 0.028), where the context leaves little doubt, and the worst learned method inside the block (0.208, behind OpenCV at 0.183).

![One test image per class, every method](results/img_grid.png)

### Task level

Mean over 3 seeds (± standard deviation over seeds). Recovered = (score − B) / (A − B), on accuracy (`results/img_reference_table.csv`, `results/img_recovered_fraction.csv`).

| Configuration | Accuracy | Macro-F1 | Recovered (accuracy) |
|---|---|---|---|
| A clean → clean | 0.947 ± 0.003 | 0.943 | |
| B clean → corrupted | 0.095 ± 0.035 | 0.037 | |
| C corrupted → corrupted | 0.835 ± 0.002 | 0.812 | 87 % |
| D clean → mean fill | 0.440 ± 0.008 | 0.287 | 41 % |
| D clean → OpenCV | 0.661 ± 0.002 | 0.618 | 66 % |
| D clean → GAN | 0.662 ± 0.006 | 0.627 | 67 % |
| D clean → VAE | 0.675 ± 0.002 | 0.627 | 68 % |
| D clean → diffusion | **0.681 ± 0.013** | **0.639** | **69 %** |
| E mean fill → mean fill | 0.841 ± 0.003 | 0.821 | 88 % |
| E OpenCV → OpenCV | **0.888 ± 0.006** | **0.875** | **93 %** |
| E GAN → GAN | 0.855 ± 0.005 | 0.836 | 89 % |
| E VAE → VAE | 0.857 ± 0.000 | 0.838 | 89 % |
| E diffusion → diffusion | 0.823 ± 0.008 | 0.805 | 85 % |

![Accuracy in configurations D and E](results/img_task_level.png)

In D the four non-trivial methods are within 0.02 of each other, about the size of the seed-to-seed spread of the diffusion model (0.013): no ranking between them is reliable. The per-class F1 (`results/img_f1_per_class.csv`) shows that they fail on different classes: with diffusion images the clean classifier recognises basophils much better (F1 0.54 against 0.20 to 0.27 for OpenCV, VAE and GAN) and lymphocytes much worse (0.37 against 0.58 to 0.70).

In E the ranking is clear and opposite to the pixel ranking among learned methods. A classifier retrained on OpenCV inpaintings is the most accurate, 0.053 above training on the corrupted images. VAE and GAN are tied, 0.02 above C. Diffusion is below C.

## Answers to the key questions

**Which method performs best, and do the two levels agree?**
On P(k) the diffusion model is first at the data level and in both D and E, so the two levels agree on the winner. Below it they disagree. KNN has a lower RMSE than interpolation (0.026 against 0.031) but interpolation gives the better MLP in E (0.595 against 0.508), while in D interpolation collapses (−0.008). A global RMSE hides where the error is: interpolation is nearly exact on most bins and badly wrong on a few large-scale bins. A model trained on clean spectra has never seen such values and extrapolates (R² of −2.03 on Ωb), while a model retrained on interpolated spectra learns to ignore them. The VAE is second on RMSE and in D, but in E it is tied with KNN and behind interpolation.
On the images the two levels do not agree. Pixel error ranks VAE, GAN, OpenCV, diffusion. Configuration D cannot separate diffusion, VAE, GAN and OpenCV. Configuration E ranks OpenCV first, VAE and GAN next, diffusion last. Our reading is that pixel error measures closeness to the truth on average, while a retrained classifier needs the reconstructions to be *consistent*: OpenCV makes the same kind of smooth, predictable fill every time, which the CNN can learn to discount, whereas the diffusion model invents a different plausible nucleus every time, sometimes of the wrong shape (see the grid), and the classifier learns from these inventions.

**Do generative models beat the simple baselines?**
On P(k), the diffusion model beats every baseline at both levels. The VAE beats them on RMSE and in D, but not in E, where interpolation is better (0.595 against 0.500). The GAN is worse than KNN at both levels; it only beats interpolation in D, where interpolation collapses. On the images, VAE and GAN beat both baselines on pixel error, but none of the three generative models beats OpenCV inpainting at the task level: they are tied with it in D and below it in E.

**Is reconstruction more useful for the tabular data or for the images?**
For the tabular data. Training directly on corrupted spectra (C) recovers 63 % of the clean performance and the diffusion reconstruction lifts this to 86 %. On the images, training on corrupted images already recovers 87 %; the best reconstruction (OpenCV) brings it to 93 %, the generative models to 89 % at most. An MLP has no notion of neighbouring bins: with different bins missing in each spectrum, every input arrives with a different set of zeroed features and the network has to learn each combination. Reconstruction puts the data back in a fixed format. A CNN is built for spatial redundancy, and half of the pixels of a cell image are enough to recognise most classes. The information also differs: a spectrum is a smooth curve governed by five parameters, so the missing bins are almost determined by the observed ones, whereas the centre of a cell is new information that no model can deduce from the border.

**Which cosmological parameters can be recovered?**
σ8 always (R² of 0.966 even on corrupted data): it sets the overall amplitude, which any handful of bins gives. Ωm is recovered by a good reconstruction (0.952 with diffusion or interpolation, against 0.529 on corrupted data): it controls the shape and the turnover at large scales. ns is partly recovered (0.741 with diffusion, for 0.881 on clean data). Ωb and h are not (0.132 and 0.301 at best), but they are poorly constrained by P(k) even on clean data (0.541 and 0.568): their signature is small oscillations and subtle shape changes, exactly what a reconstruction smooths out.

**What are the risks of reconstructed data?**
A reconstruction is a guess that looks like a measurement. The diffusion grid shows cells whose nucleus was redrawn with a different shape, which is precisely the feature that separates blood-cell classes: the image is realistic and wrong, and nothing in it says which pixels were invented. The task-level results show the consequence: a classifier trained on diffusion reconstructions is less accurate (0.823) than one trained on the corrupted images (0.835), because it learns the habits of the generative model instead of biology. Blurry reconstructions are at least visibly unreliable. The uncertainty the models report is too small: on the missing P(k) bins of the test set, the true value falls within two standard deviations for 81 % of the bins with the diffusion model and 35 % with the VAE, where 95 % is expected (`results/pk_calibration.csv`). Finally, a reconstruction can only reproduce what the training distribution contains, so a rare cell or an unusual cosmology is pulled towards the average.

## Conclusion

**Power spectra.** The diffusion model is the best method: lowest error on the missing bins (0.013), 83 % of the clean performance recovered in D and 86 % in E, and the only method that works well both with a model trained on clean data and with a retrained one. If the downstream model can be retrained, plain interpolation comes close (83 % in E) for no training cost, but it fails with a model trained on clean data (32 % in D). The VAE is a solid second in D but is caught by the baselines in E. The GAN is the weakest generative model. Here the two levels of evaluation give the same winner.

**Images.** No generative model is worth its cost for this task. The VAE gives the most accurate pixels, but at the task level the best method is OpenCV inpainting (0.888 accuracy in E, 93 % of the clean performance), and training directly on the corrupted images already gives 0.835. The diffusion model produces the most realistic cells and the worst retrained classifier. The two levels of evaluation give different rankings, so for images a pixel metric is not a reliable proxy for the usefulness of a reconstruction.

## Limitations

- Single split, 200 test spectra for P(k); 5 seeds for the MLP and 3 for the CNN. The seeds vary the downstream model only: each generative model was trained once, so its own training variance is not measured.
- The image GAN was trained on the first 3,000 training images for 5 epochs, the VAE on all 11,959 images for 40 epochs and the diffusion model for 25. The GAN is at a disadvantage.
- Hyperparameters were tuned lightly (VAE) or not at all (GAN).
- The image diffusion model used here was retrained with the same script on an NVIDIA GPU (the original reconstructions, made on an Apple GPU, were not available). Its test error on the missing pixels is the same as the original run (RMSE 0.148).
- The VAE image reconstructions are rebuilt by `eval_images.py` from the checkpoint `VAE/img_vae.pt`, with the imputation of the notebook.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; source .venv/bin/activate elsewhere
pip install torch --index-url https://download.pytorch.org/whl/cu128   # for an NVIDIA GPU; skip on CPU / Apple
pip install -r requirements.txt
# put the .npz files of the subject in data/ (or set TRACK1_DATA=/path/to/data)

jupyter nbconvert --execute --inplace reference_baselines.ipynb VAE/vae_pk.ipynb VAE/vae_bloodmnist.ipynb
python GAN/pk_gan.py
python GAN/bloodmnist_gan.py
python Diffusion/diffusion_pk.py
SAMPLE_BATCH=64 python Diffusion/diffusion_images.py   # ~25 min training + ~20 min sampling on an 8 GB RTX 4060 Ti

python evaluation/eval_pk.py                # every P(k) method, same MLP and 5 seeds -> results/pk_*
python evaluation/eval_images.py            # every image method, same CNN and 3 seeds -> results/img_*
```

`SAMPLE_BATCH` sets how many images are sampled at once (default 256, which needs more than 8 GB of GPU memory). `SKIP_TRAIN=1` reuses the saved checkpoint and only samples. The image reconstructions (`*.npz`, about 170 MB each) are not versioned: they exceed GitHub's file size limit.

## References

- Villaescusa-Navarro et al. (2020), *The Quijote simulations*, ApJS 250, 2.
- Yang et al. (2023), *MedMNIST v2*, Scientific Data 10, 41. Original images: Acevedo et al. (2020), Data in Brief 30, 105474.
- Yoon, Jordon and van der Schaar (2018), *GAIN: Missing Data Imputation using Generative Adversarial Nets*, ICML.
- Tashiro et al. (2021), *CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation*, NeurIPS.
- Song, Meng and Ermon (2021), *Denoising Diffusion Implicit Models*, ICLR.
- Rybkin, Daniilidis and Levine (2021), *Simple and Effective VAE Training with Calibrated Decoders*, ICML.
