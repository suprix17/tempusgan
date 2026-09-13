# Experiments

Two temporal pharmaceutical datasets. VectGAN is not part of this release; comparisons use real data, TempusGAN, CTGAN, TVAE and a Gaussian copula.

## Long-acting injectables

Source table: `lai/data/Dataset_17_feat.xlsx` (Bannigan et al.). Nested CV is **group-aware**: outer `GroupShuffleSplit` holds out drug–polymer groups.

| Protocol | Command |
| --- | --- |
| 80/20, 0.25× synthetic | `python experiments/lai/nested_cv.py --models LGBM --synths TempusGan Normal --test-size 0.2 --synth-ratio 0.25` |
| 50/50, 2× synthetic | `python experiments/lai/nested_cv.py --models LGBM --synths TempusGan Normal --test-size 0.5 --synth-ratio 2.0` |

Stored means: `lai/results/split_80_20/pivot_mae.csv`, `lai/results/split_50_50/pivot_mae.csv`. Fold files: `lai/results/folds/`.

## Polysaccharide coatings

Source table: `coating/data/coating_release.xlsx` (Abdalla et al.). Spectra are baseline-corrected and downsampled (`process_spectra.py`). TempusGAN is trained on the joint spectrum + release table with 3× synthetic rows.

```bash
python experiments/coating/nested_cv.py --models XGBoost --synths TempusGan Normal
```

Stored pivots: `coating/results/pivot_mae.csv`, `pivot_mse.csv`, `pivot_r2.csv`. Fold scores: `coating/results/cv_scores/`.

## Reprint tables

```bash
python experiments/summarize_results.py
```
