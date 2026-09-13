"""Nested group-aware CV for LAI release prediction with optional TempusGAN augmentation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from ngboost import NGBRegressor
from sklearn import linear_model
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tempusgan import TempusGAN  # noqa: E402

try:
    from ctgan import CTGAN
    from sdv.metadata.single_table import SingleTableMetadata
    from sdv.single_table import GaussianCopulaSynthesizer, TVAESynthesizer
except ImportError:  # baselines are optional if you only train TempusGAN / real data
    CTGAN = None
    SingleTableMetadata = None
    GaussianCopulaSynthesizer = None
    TVAESynthesizer = None


DISCRETE_COLUMNS = ["DP_Group", "Experimental_index"]
DEFAULT_DATA = ROOT / "experiments" / "lai" / "data" / "Dataset_17_feat.xlsx"


def _require_sdv(name: str) -> None:
    if CTGAN is None:
        raise ImportError(f"{name} requires ctgan/sdv. Install extras: pip install -e '.[baselines]'")


class NestedCV:
    def __init__(self, datafile: Path | str, model_type: str, test_size: float = 0.2) -> None:
        self.df = pd.read_excel(datafile)
        self.model_type = model_type
        self.test_size = test_size
        self.user_defined_model, self.p_grid = self._build_model(model_type)

    @staticmethod
    def _build_model(model_type: str):
        if model_type == "MLR":
            return LinearRegression(), {"fit_intercept": [True, False], "positive": [True, False]}
        if model_type == "lasso":
            return linear_model.Lasso(), {"alpha": [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0], "positive": [True, False]}
        if model_type == "kNN":
            return KNeighborsRegressor(), {
                "n_neighbors": [2, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 50],
                "weights": ["uniform", "distance"],
                "algorithm": ["auto", "ball_tree", "kd_tree", "brute"],
                "leaf_size": [10, 30, 50, 75, 100],
                "p": [1, 2],
                "metric": ["minkowski"],
            }
        if model_type == "PLS":
            return PLSRegression(), {"n_components": [2, 4, 6], "max_iter": [250, 500, 750, 1000]}
        if model_type == "SVR":
            return SVR(), [
                {"kernel": ["linear"], "gamma": ["scale", "auto"], "C": [0.1, 0.5, 1, 2], "epsilon": [0.001, 0.005, 0.01, 0.05, 0.1, 0.15, 0.2], "shrinking": [True, False]},
                {"kernel": ["rbf"], "gamma": ["scale", "auto"], "C": [0.1, 0.5, 1, 2], "epsilon": [0.001, 0.005, 0.01, 0.05, 0.1, 0.15, 0.2], "shrinking": [True, False]},
                {"kernel": ["poly"], "degree": [2, 3, 4, 5, 6], "gamma": ["scale", "auto"], "C": [0.1, 0.5, 1, 2], "epsilon": [0.001, 0.005, 0.01, 0.05, 0.1, 0.15, 0.2], "shrinking": [True, False]},
                {"kernel": ["sigmoid"], "gamma": ["scale", "auto"], "C": [0.1, 0.5, 1, 2], "epsilon": [0.001, 0.005, 0.01, 0.05, 0.1, 0.15, 0.2], "shrinking": [True, False]},
            ]
        if model_type == "DT":
            return DecisionTreeRegressor(random_state=4), {
                "criterion": ["squared_error", "friedman_mse", "absolute_error", "poisson"],
                "splitter": ["best", "random"],
                "max_depth": [None],
                "min_samples_split": [2, 4, 6],
                "min_samples_leaf": [1, 2, 4],
                "max_features": [None, 1.0, "sqrt", "log2"],
                "ccp_alpha": [0, 0.05, 0.1, 0.15],
            }
        if model_type == "RF":
            return RandomForestRegressor(random_state=4), {
                "n_estimators": [100, 300, 400],
                "criterion": ["squared_error", "absolute_error"],
                "max_depth": [None],
                "min_samples_split": [2, 4, 6, 8],
                "min_samples_leaf": [1, 2, 4],
                "max_features": [1.0, "sqrt"],
                "bootstrap": [True],
                "oob_score": [True],
                "ccp_alpha": [0, 0.005, 0.01],
            }
        if model_type == "LGBM":
            return LGBMRegressor(random_state=4), {
                "n_estimators": [100, 150, 200, 250, 300, 400, 500, 600],
                "boosting_type": ["gbdt", "dart", "goss"],
                "num_leaves": [16, 32, 64, 128, 256],
                "learning_rate": [0.1, 0.01, 0.001, 0.0001],
                "min_child_weight": [0.001, 0.01, 0.1, 1.0, 10.0],
                "subsample": [0.4, 0.6, 0.8, 1.0],
                "min_child_samples": [2, 10, 20, 40, 100],
                "reg_alpha": [0, 0.005, 0.01, 0.015],
                "reg_lambda": [0, 0.005, 0.01, 0.015],
            }
        if model_type == "XGB":
            return XGBRegressor(objective="reg:squarederror"), {
                "booster": ["gbtree", "gblinear", "dart"],
                "n_estimators": [100, 150, 300, 400],
                "max_depth": [3, 4, 5, 6, 7, 8, 9, 10],
                "gamma": [0, 2, 4, 6, 8, 10],
                "learning_rate": [0.3, 0.2, 0.1, 0.05, 0.01],
                "subsample": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                "min_child_weight": [1.0, 2.0, 4.0, 5.0],
                "max_delta_step": [1, 2, 4, 6, 8, 10],
                "reg_alpha": [0.001, 0.01, 0.1],
                "reg_lambda": [0.001, 0.01, 0.1],
            }
        if model_type == "NGB":
            bases = [DecisionTreeRegressor(criterion="squared_error", max_depth=d) for d in (2, 4, 8, 12, 16, 32)]
            return NGBRegressor(), {
                "n_estimators": [100, 200, 300, 400, 500, 600, 800],
                "learning_rate": [0.1, 0.01, 0.001],
                "minibatch_frac": [1.0, 0.8, 0.5],
                "col_sample": [1, 0.8, 0.5],
                "Base": bases,
            }
        raise ValueError(f"Unknown model_type '{model_type}'")

    def input_target(self) -> None:
        x = self.df.drop(["Experimental_index", "DP_Group", "Release"], axis="columns")
        self.X = StandardScaler().fit_transform(x)
        self.Y = self.df["Release"]
        self.G = self.df["DP_Group"]
        self.E = self.df["Experimental_index"]
        self.T = self.df["Time"]
        self.X_cols = x.columns

    def _synthesize(self, train_df: pd.DataFrame, synth_type: str, n: int) -> pd.DataFrame:
        if synth_type == "TempusGan":
            model = TempusGAN.for_lai()
            model.fit(train_data=train_df, discrete_columns=DISCRETE_COLUMNS)
            return model.sample(n=n)
        _require_sdv(synth_type)
        if synth_type == "CTGAN":
            ct = CTGAN(epochs=200)
            ct.fit(train_df, discrete_columns=DISCRETE_COLUMNS)
            return ct.sample(n)
        meta = SingleTableMetadata()
        meta.detect_from_dataframe(train_df)
        for col in DISCRETE_COLUMNS:
            meta.update_column(col, sdtype="categorical")
        if synth_type == "Gaussian Copula":
            gc = GaussianCopulaSynthesizer(metadata=meta)
            gc.fit(train_df)
            return gc.sample(num_rows=n)
        if synth_type == "TVAE":
            tvae = TVAESynthesizer(metadata=meta, epochs=200)
            tvae.fit(train_df)
            return tvae.sample(num_rows=n)
        raise ValueError(f"Unknown synth_type '{synth_type}'")

    def cross_validation(self, n_trials: int, synth_type: str, synth_ratio: float) -> None:
        self.itr_number, self.outer_results, self.inner_results = [], [], []
        self.model_params, self.G_test_list, self.y_test_list = [], [], []
        self.E_test_list, self.T_test_list, self.pred_list = [], [], []

        for i in range(n_trials):
            cv_outer = GroupShuffleSplit(n_splits=1, test_size=self.test_size, random_state=i)
            for train_index, test_index in cv_outer.split(self.X, self.Y, self.G):
                x_train, x_test = self.X[train_index], self.X[test_index]
                y_train, y_test = self.Y.iloc[train_index], self.Y.iloc[test_index]
                g_train, g_test = self.G.iloc[train_index], self.G.iloc[test_index]
                e_train, e_test = self.E.iloc[train_index], self.E.iloc[test_index]
                t_test = self.T.iloc[test_index]

                if synth_type == "Normal":
                    x_aug, y_aug, g_aug = x_train, y_train.to_numpy(), g_train.to_numpy()
                else:
                    sd = pd.concat(
                        [
                            pd.DataFrame(x_train, columns=self.X_cols).reset_index(drop=True),
                            pd.Series(g_train.to_numpy(), name="DP_Group").astype(str),
                            pd.Series(y_train.to_numpy(), name="Release").astype(float),
                            pd.Series(e_train.to_numpy(), name="Experimental_index").astype(str),
                        ],
                        axis=1,
                    )
                    syn = self._synthesize(sd, synth_type, n=int(synth_ratio * len(x_train)))
                    x_aug = pd.concat([pd.DataFrame(x_train, columns=self.X_cols), syn[self.X_cols]], ignore_index=True).to_numpy()
                    y_aug = pd.concat([pd.Series(y_train.to_numpy()), syn["Release"]], ignore_index=True).to_numpy()
                    g_aug = pd.concat([pd.Series(g_train.to_numpy()), syn["DP_Group"]], ignore_index=True).to_numpy()

                self.G_test_list.append(np.array(g_test))
                self.E_test_list.append(np.array(e_test))
                self.T_test_list.append(np.array(t_test))
                self.y_test_list.append(np.array(y_test))

                search = RandomizedSearchCV(
                    self.user_defined_model,
                    self.p_grid,
                    n_iter=100,
                    verbose=0,
                    scoring="neg_mean_absolute_error",
                    cv=GroupKFold(n_splits=10),
                    n_jobs=-2,
                    refit=True,
                )
                result = search.fit(x_aug, y_aug, groups=g_aug)
                yhat = result.best_estimator_.predict(x_test)
                acc = mean_absolute_error(y_test, yhat)
                self.pred_list.append(yhat)
                self.itr_number.append(i + 1)
                self.inner_results.append(abs(result.best_score_))
                self.outer_results.append(acc)
                self.model_params.append(result.best_params_)
                print(f"Iter {i + 1}/{n_trials}  test MAE={acc:.4f}  valid MAE={abs(result.best_score_):.4f}")

    def save_results(self, out_dir: Path, tag: str, model_name: str) -> pd.DataFrame:
        out_dir.mkdir(parents=True, exist_ok=True)
        cv_dataset = pd.DataFrame(
            {
                "Iter": self.itr_number,
                "Valid Score": self.inner_results,
                "Test Score": self.outer_results,
                "Model Parms": self.model_params,
            }
        )
        cv_dataset.to_csv(out_dir / f"nested_cv_results_{tag}_{model_name}.csv", index=False)
        return cv_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LAI nested CV with TempusGAN augmentation")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--models", nargs="+", default=["LGBM"])
    p.add_argument("--synths", nargs="+", default=["TempusGan", "Normal", "CTGAN", "TVAE", "Gaussian Copula"])
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--test-size", type=float, default=0.2, help="0.2 for 80/20, 0.5 for 50/50")
    p.add_argument("--synth-ratio", type=float, default=0.25, help="0.25 for 80/20, 2.0 for 50/50")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    split = "split_80_20" if args.test_size <= 0.25 else "split_50_50"
    out_root = args.out or (ROOT / "experiments" / "lai" / "results" / "folds" / split)
    for model_name in args.models:
        for synth in args.synths:
            print(f"\n==== {model_name} | {synth} ====")
            runner = NestedCV(args.data, model_name, test_size=args.test_size)
            runner.input_target()
            runner.cross_validation(args.trials, synth, args.synth_ratio)
            runner.save_results(out_root / synth, tag=synth, model_name=model_name)


if __name__ == "__main__":
    main()
