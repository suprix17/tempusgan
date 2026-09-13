"""5×5 nested CV for polysaccharide coating release with TempusGAN augmentation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn import svm
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tempusgan import TempusGAN  # noqa: E402
from process_spectra import process_spectrum_dataframe  # noqa: E402

try:
    from ctgan import CTGAN
    from sdv.metadata.single_table import SingleTableMetadata
    from sdv.single_table import GaussianCopulaSynthesizer, TVAESynthesizer
except ImportError:
    CTGAN = None
    SingleTableMetadata = None
    GaussianCopulaSynthesizer = None
    TVAESynthesizer = None

DATA = Path(__file__).resolve().parent / "data" / "coating_release.xlsx"
TARGET = "__target__"


def get_model_and_params(model_name: str):
    if model_name == "LightGBM":
        return LGBMRegressor(verbosity=-1), {
            "n_estimators": [100, 150, 300, 400],
            "max_depth": [5, 10, 15, 20],
            "learning_rate": [0.0001, 0.001, 0.01, 0.1],
            "subsample": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "min_child_samples": [10, 20, 30, 40],
            "colsample_bytree": [0.7, 0.8, 0.9],
            "reg_alpha": [0.001, 0.01, 0.1],
            "reg_lambda": [0.001, 0.01, 0.1],
        }
    if model_name == "XGBoost":
        return XGBRegressor(), {
            "booster": ["gbtree", "dart"],
            "n_estimators": [100, 200, 300, 400],
            "max_depth": [3, 6, 9, 12],
            "gamma": [0, 1, 3, 5],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.5, 0.7, 0.9],
            "min_child_weight": [1, 2, 3, 4],
            "reg_alpha": [0, 0.1, 0.5],
            "reg_lambda": [1, 0.1, 0.01],
        }
    if model_name == "KNN":
        return KNeighborsRegressor(), {
            "n_neighbors": np.arange(1, 31),
            "p": [1, 2, 3],
            "weights": ["uniform", "distance"],
            "algorithm": ["auto", "ball_tree", "kd_tree", "brute"],
        }
    if model_name == "SVM":
        return svm.SVR(), {
            "C": [0.1, 1, 10, 100, 1000],
            "gamma": [1, 0.1, 0.01, 0.001, 0.0001, "scale", "auto"],
            "kernel": ["linear", "poly", "rbf", "sigmoid"],
        }
    if model_name == "RF":
        return RandomForestRegressor(), {
            "n_estimators": [100, 200, 300, 400, 500],
            "max_depth": [10, 20, 30, 40, 50, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", 1.0],
            "bootstrap": [True, False],
        }
    raise ValueError(f"Unsupported model name: {model_name}")


def synthesize(train_df: pd.DataFrame, tag: str, n: int) -> pd.DataFrame:
    if tag == "TempusGan":
        model = TempusGAN.for_coating()
        model.fit(train_data=train_df)
        return model.sample(n=n)
    if CTGAN is None:
        raise ImportError("Baseline synthesizers require ctgan/sdv.")
    if tag == "CTGAN":
        ct = CTGAN(epochs=1000)
        ct.fit(train_df)
        return ct.sample(n)
    meta = SingleTableMetadata()
    meta.detect_from_dataframe(train_df)
    if tag == "Gaussian Copula":
        gc = GaussianCopulaSynthesizer(metadata=meta)
        gc.fit(train_df)
        return gc.sample(n)
    if tag == "TVAE":
        tvae = TVAESynthesizer(metadata=meta, epochs=1000)
        tvae.fit(train_df)
        return tvae.sample(n)
    raise ValueError(tag)


def nested_cross_validation(x, y, model_name: str, data_tag: str, out_dir: Path, n_loops: int = 5, n_splits: int = 5) -> pd.DataFrame:
    model, params = get_model_and_params(model_name)
    rows = []
    for i in range(n_loops):
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=i)
        scaler = MinMaxScaler().fit(x_train)
        x_train_s = pd.DataFrame(scaler.transform(x_train), columns=x_train.columns)
        x_test_s = pd.DataFrame(scaler.transform(x_test), columns=x_train.columns)
        if data_tag == "Normal":
            x_t, y_t = x_train_s, y_train.reset_index(drop=True)
        else:
            train_df = x_train_s.copy()
            train_df[TARGET] = y_train.reset_index(drop=True)
            syn = synthesize(train_df, data_tag, n=int(3 * len(train_df)))
            aug = pd.concat([train_df, syn], ignore_index=True)
            y_t = aug[TARGET]
            x_t = aug.drop(columns=[TARGET])
        search = RandomizedSearchCV(
            model, params, n_iter=100, scoring="r2", n_jobs=-2, cv=KFold(n_splits=n_splits, shuffle=True, random_state=42), random_state=42
        )
        search.fit(x_t, y_t)
        pred = search.predict(x_test_s)
        rows.append(
            {
                "Iteration": i + 1,
                "R2 Score": r2_score(y_test, pred),
                "MAE": mean_absolute_error(y_test, pred),
                "MSE": mean_squared_error(y_test, pred),
                "Best Model Parameters": search.best_params_,
            }
        )
        print(f"{model_name} {data_tag} fold {i + 1}: MAE={rows[-1]['MAE']:.4f} R2={rows[-1]['R2 Score']:.4f}")
    results = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / f"{data_tag}_{model_name}_cv_scores.csv", index=False)
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["XGBoost"])
    p.add_argument("--synths", nargs="+", default=["TempusGan", "Normal"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_excel(DATA, sheet_name="all_data")
    df.columns = [str(c) for c in df.columns]
    df = df.drop(["polysaccharide name"], axis=1)
    processed = process_spectrum_dataframe(df, downsample=20, xlsx=DATA)
    x = processed.drop(["release", "index"], axis=1)
    y = processed["release"]
    out = Path(__file__).resolve().parent / "results" / "cv_scores"
    for tag in args.synths:
        for model_name in args.models:
            nested_cross_validation(x, y, model_name, tag, out)


if __name__ == "__main__":
    main()
