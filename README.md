# TempusGAN

**Time-aware variational-adversarial synthesis of pharmaceutical release kinetics.**

TempusGAN generates realistic drug-release trajectories from small, noisy formulation datasets. A convolutional encoder captures local kinetic structure; a linear-attention transformer captures long-range temporal dependence; a conditional WGAN-GP decoder samples new profiles that can be mixed back into training sets for downstream regression.

This repository contains the **model**, the **two temporal case studies** (long-acting injectables and polysaccharide coatings), and the **nested cross-validation results** reported for TempusGAN.

<p align="center">
  <img src="docs/paper_figures/image1.png" alt="TempusGAN architecture" width="720"/>
</p>

---

## Highlights

| Setting | Best model | Real data only | **TempusGAN** | Published baseline |
| --- | --- | ---: | ---: | ---: |
| LAI, 80/20 split (test MAE) | LightGBM | 0.121 | **0.112** | 0.114 (Bannigan et al.) |
| LAI, 50/50 split (test MAE) | LightGBM | - | **0.130** | other synthesizers >= 0.155 |
| Coatings, 5x5 nested CV (MAE / R2) | XGBoost | 0.085 / 0.789 | **0.075 / 0.823** | other synthesizers MAE >= 0.102 |

On LAI 80/20 LightGBM, a one-tailed paired t-test of fold-level test MAE finds TempusGAN significantly better than real data alone (p = 0.007). On coatings XGBoost, TempusGAN is also significantly better than real data (p = 0.047). Distributional similarity to the training set (KS / TV / KL) is not the success criterion: TempusGAN is scored by whether synthetic kinetics regularise **unseen real release**.

---

## Architecture

1. **Encoder.** Each row is a sequence over features. A residual 1-D CNN extracts local structure; a linear-attention transformer (ELU feature map, O(N) attention) aggregates long-range interactions; a pooled head parameterises q(z | x).
2. **Decoder / generator.** A latent draw z is concatenated with a discrete condition vector sampled from the empirical training distribution. Condition and target tokens pass through LAT + CNN and are interpolated to the original width.
3. **Discriminator.** An MLP scores real vs generated samples under a Wasserstein objective with gradient penalty. Instance noise on discriminator inputs decays linearly across epochs.
4. **Sampling.** The decoder oversamples (~3x) from p(z) and keeps the highest-scoring subset.

```python
from tempusgan import TempusGAN

model = TempusGAN.for_lai()          # or TempusGAN.for_coating()
model.fit(train_df, discrete_columns=["DP_Group", "Experimental_index"])
synthetic = model.sample(n=len(train_df) // 4)
```

See `examples/quickstart.py`.

---

## Repository layout

```
src/tempusgan/                 installable package
examples/quickstart.py
experiments/
  lai/                         Bannigan LAI table, 10x10 grouped nested CV
  coating/                     Raman coating data, 5x5 nested CV
  summarize_results.py         reprint tables and paired t-tests
docs/paper_figures/            manuscript figures
```

---

## Installation

Python 3.10+. CUDA is used when available.

```bash
git clone https://github.com/subodhdhabalia/tempusgan.git
cd tempusgan
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[experiments,baselines]"
```

`baselines` installs CTGAN / TVAE / Gaussian Copula. TempusGAN itself only needs PyTorch, NumPy, pandas and scikit-learn.

---

## Datasets

### Long-acting injectables (LAI)

Multi-week fractional release for polymer-drug combinations (3,783 rows). Categorical identifiers (`DP_Group`, `Experimental_index`) are TempusGAN conditions. Nested CV holds out **groups**, not random rows.

| Protocol | Outer split | Synthetic expansion | Metric |
| --- | --- | --- | --- |
| split_80_20 | GroupShuffleSplit 20% groups | 0.25 x train | MAE |
| split_50_50 | GroupShuffleSplit 50% groups | 2 x train | MAE |

Source: Bannigan et al., Nature Communications (ML for polymeric LAIs). File: `experiments/lai/data/Dataset_17_feat.xlsx`.

```bash
python experiments/lai/nested_cv.py --models LGBM --synths TempusGan Normal --test-size 0.2 --synth-ratio 0.25
python experiments/lai/nested_cv.py --models LGBM --synths TempusGan Normal --test-size 0.5 --synth-ratio 2.0
```

### Polysaccharide coating release

Raman spectra of chemically modified polysaccharide coatings (Abdalla et al., Journal of Controlled Release). Spectra are baseline-corrected, Savitzky-Golay smoothed, and downsampled (factor 20). TempusGAN trains on the joint (spectrum + release) table with **3x** synthetic rows.

```bash
python experiments/coating/nested_cv.py --models XGBoost --synths TempusGan Normal
```

---

## Results

### LAI mean nested-CV test MAE (80/20)

| Model | Real | **TempusGAN** | CTGAN | TVAE | Gaussian Copula |
| --- | ---: | ---: | ---: | ---: | ---: |
| LGBM | 0.121 | **0.112** | 0.130 | 0.125 | 0.127 |
| NGB | 0.122 | **0.114** | 0.146 | 0.136 | 0.131 |
| RF | 0.122 | **0.117** | 0.134 | 0.139 | 0.132 |
| XGB | 0.123 | **0.118** | 0.138 | 0.138 | 0.137 |
| DT | 0.164 | **0.148** | 0.188 | 0.192 | 0.164 |

TempusGAN is the only synthesizer that beats the real-data LightGBM baseline and the originally published MAE of 0.114.

### LAI 50/50 scarcity protocol (LightGBM MAE)

TempusGAN **0.130**, Gaussian Copula 0.155, TVAE 0.176, CTGAN 0.188. Augmentation helps under scarcity but does not replace a larger real training split.

### Coatings mean 5x5 nested-CV scores

| Model | Metric | Real | **TempusGAN** | CTGAN | TVAE | Gaussian Copula |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | MAE | 0.085 | **0.075** | 0.121 | 0.102 | 0.102 |
| XGBoost | R2 | 0.789 | **0.823** | 0.714 | 0.765 | 0.774 |
| kNN | MAE | 0.136 | **0.126** | 0.181 | 0.171 | 0.155 |
| LightGBM | MAE | 0.092 | 0.096 | 0.135 | 0.103 | 0.108 |

Reprint stored tables:

```bash
python experiments/summarize_results.py
```

---

## Hyperparameters (reported runs)

| | LAI | Coatings |
| --- | --- | --- |
| hidden / latent / layers / heads | 128 / 64 / 2 / 8 | 128 / 64 / 2 / 8 |
| epochs | 200 | 1000 |
| batch size | 64 | 128 |
| encoder / decoder / disc. LR | 1e-3 / 1e-3 / 2e-3 | 1e-4 / 1e-4 / 2e-4 |
| LR step / gamma | 20 / 1.0 | 200 / 0.75 |
| instance noise | 0.10 -> 0.01 | 0.10 -> 0.01 |

Presets: `TempusGAN.for_lai()` and `TempusGAN.for_coating()`.

---

## Engineering notes

The original lab scripts inlined TempusGAN repeatedly and mixed unused imports. This repository ships one implementation (`src/tempusgan/model.py`) with `save`/`load`, seeds, and a working `num_layers`; experiment entry points import the package; VectGAN is omitted from the public comparison (CTGAN, TVAE and Gaussian Copula remain). Fold-level CSVs are kept so statistics can be recomputed without re-training.

Full nested CV (many models x synthesizers x outer loops, each with a GAN fit) is computationally heavy. The numbers above are the completed runs under `experiments/*/results`.

---

## Citation

Cite the TempusGAN manuscript (Abdalla, Dhabalia, et al.) and the source experimental studies:

- Bannigan et al., machine-learning models for polymeric long-acting injectables.
- Abdalla et al., Journal of Controlled Release, Raman spectra predict drug release from polysaccharide coatings.

See `CITATION.cff`.

## Licence

MIT. Experimental tables are included for computational reproducibility; respect the licences of the original data publications if you reuse them independently.

## Authors

Youssef Abdalla, **Subodh Dhabalia**, Marissa Taub, Eleanor Hilton, Priya Akkaraju, Alexander Milanovic, Mine Orlu, Abdul W. Basit, Michael T. Cook, Tapabrata Chakraborti, David Shorthouse (UCL School of Pharmacy and collaborators).
