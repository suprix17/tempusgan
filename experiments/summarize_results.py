"""Summarise published TempusGAN nested-CV results and one-tailed paired t-tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
FOCUS = ["Normal", "TempusGan", "CTGAN", "TVAE", "Gaussian Copula"]


def _read_pivot(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    keep = [c for c in df.columns if c == "Model" or c in FOCUS]
    return df[keep]


def paired_ttest_from_folds(fold_dir: Path, model: str, alternative: str = "greater") -> pd.DataFrame:
    """Compare Normal vs synthesizer test MAE using one-tailed paired t-test (H1: synth worse)."""
    normal_path = next(fold_dir.joinpath("Normal").glob(f"*_{model}.csv"))
    normal = pd.read_csv(normal_path)
    rows = []
    for synth in FOCUS:
        if synth == "Normal":
            continue
        path = next(fold_dir.joinpath(synth).glob(f"*_{model}.csv"), None)
        if path is None:
            continue
        other = pd.read_csv(path)
        merged = pd.merge(
            normal[["Iter", "Test Score"]].rename(columns={"Test Score": "Normal"}),
            other[["Iter", "Test Score"]].rename(columns={"Test Score": "Synth"}),
            on="Iter",
        )
        _, p = stats.ttest_rel(merged["Synth"], merged["Normal"], alternative=alternative)
        rows.append(
            {
                "Comparison": f"Normal vs. {synth}",
                "Mean MAE (Normal)": merged["Normal"].mean(),
                "Mean MAE (Synth)": merged["Synth"].mean(),
                "P-value": p,
                "Significant (p < 0.05)": "Yes" if p < 0.05 else "No",
            }
        )
    return pd.DataFrame(rows)


def coating_xgb_ttest() -> pd.DataFrame:
    scores_dir = ROOT / "experiments" / "coating" / "results" / "cv_scores"
    normal = pd.read_csv(scores_dir / "Normal_XGBoost_cv_scores.csv")
    rows = []
    for synth in FOCUS:
        if synth == "Normal":
            continue
        path = scores_dir / f"{synth}_XGBoost_cv_scores.csv"
        if not path.exists():
            continue
        other = pd.read_csv(path)
        merged = pd.merge(
            normal[["Iteration", "MAE"]].rename(columns={"MAE": "Normal"}),
            other[["Iteration", "MAE"]].rename(columns={"MAE": "Synth"}),
            on="Iteration",
        )
        # One-tailed: is Normal MAE greater than TempusGAN (TempusGAN better)?
        _, p = stats.ttest_rel(merged["Normal"], merged["Synth"], alternative="greater")
        rows.append(
            {
                "Comparison": f"Normal vs. {synth}",
                "Mean MAE (Normal)": merged["Normal"].mean(),
                "Mean MAE (Synth)": merged["Synth"].mean(),
                "P-value (Normal worse)": p,
                "TempusGAN/synth better (p < 0.05)": "Yes" if p < 0.05 else "No",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    lai80 = _read_pivot(ROOT / "experiments" / "lai" / "results" / "split_80_20" / "pivot_mae.csv")
    lai50 = _read_pivot(ROOT / "experiments" / "lai" / "results" / "split_50_50" / "pivot_mae.csv")
    coat_mae = _read_pivot(ROOT / "experiments" / "coating" / "results" / "pivot_mae.csv")
    coat_r2 = _read_pivot(ROOT / "experiments" / "coating" / "results" / "pivot_r2.csv")

    print("=== LAI 80/20 mean test MAE ===")
    print(lai80.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== LAI 50/50 mean test MAE ===")
    print(lai50.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Coating mean test MAE ===")
    print(coat_mae.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Coating mean test R2 ===")
    print(coat_r2.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== LAI 80/20 LGBM paired t-test (H1: synth MAE > real MAE) ===")
    print(paired_ttest_from_folds(ROOT / "experiments" / "lai" / "results" / "folds" / "split_80_20", "LGBM").to_string(index=False))
    print("\n=== Coating XGBoost paired t-test (H1: real MAE > synth MAE) ===")
    print(coating_xgb_ttest().to_string(index=False))


if __name__ == "__main__":
    main()
