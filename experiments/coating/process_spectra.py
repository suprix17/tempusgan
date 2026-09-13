"""Process Raman spectra: polynomial baseline, Savitzky–Golay smooth, optional downsample."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.preprocessing import LabelEncoder

DEFAULT_XLSX = Path(__file__).resolve().parent / "data" / "coating_release.xlsx"


def load_wavenumbers(xlsx: Path = DEFAULT_XLSX) -> np.ndarray:
    return pd.read_excel(xlsx, sheet_name="x")["x"].to_numpy()


def process_individual_spectrum(
    y: pd.Series | np.ndarray,
    x_values: np.ndarray | None = None,
    show_plot: bool = False,
    downsample: int | None = 15,
    xlsx: Path = DEFAULT_XLSX,
) -> np.ndarray:
    if x_values is None:
        x_values = load_wavenumbers(xlsx)
    y = np.asarray(y, dtype=np.float64)
    baseline = np.polyval(np.polyfit(x_values, y, deg=3), x_values)
    y_corrected = y - baseline
    y_smoothed = savgol_filter(y_corrected, window_length=51, polyorder=3)
    y_out = y_smoothed[::downsample] if downsample is not None else y_smoothed
    if show_plot:
        plt.figure()
        plt.plot(x_values, y, label="Original")
        plt.plot(x_values, y_corrected, label="Baseline-corrected")
        plt.plot(x_values, y_smoothed, label="Smoothed")
        plt.legend()
        plt.show()
    return y_out


def process_spectrum_dataframe(
    spectrum_df: pd.DataFrame,
    downsample: int | None = None,
    encode_labels: bool = True,
    xlsx: Path = DEFAULT_XLSX,
) -> pd.DataFrame:
    columns_to_keep = ["medium", "time", "release", "index"]
    columns_to_process = spectrum_df.drop(columns=columns_to_keep).columns
    df = spectrum_df.copy()
    if encode_labels:
        df["medium"] = LabelEncoder().fit_transform(df["medium"])
    x_values = load_wavenumbers(xlsx)
    rows = []
    for _, row_data in df.iterrows():
        processed = process_individual_spectrum(
            row_data[columns_to_process], x_values=x_values, downsample=downsample, xlsx=xlsx
        )
        downsampled_columns = columns_to_process[::downsample] if downsample is not None else columns_to_process
        if len(processed) != len(downsampled_columns):
            raise ValueError("Processed spectrum length does not match downsampled columns.")
        new_row = {col: processed[i] for i, col in enumerate(downsampled_columns)}
        new_row.update(row_data[columns_to_keep].to_dict())
        rows.append(new_row)
    return pd.DataFrame(rows)
