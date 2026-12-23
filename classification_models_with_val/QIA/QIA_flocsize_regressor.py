"""
Random-forest regressor: floc-size composition (Klein / Middelgroot / Groot /
Gedispergeerd, %) from floc QIA metrics, one sample per experiment.

Features per experiment: summed floc-size counts converted to fractions of the
summed n_flocs, the mean n_flocs per image, and the mean of the general floc
metrics.
Predictions are clipped at 0 and rescaled to sum to 100 %.

Hyper-parameters are chosen on the validation sheet (Total MAE after
rescaling); metrics are reported on train, validation and test.

Split:   outputs/data_exploration/train_val_test_splits/flocsizes_train_val_test_split.xlsx
Output:  outputs/model_results/<run_name>/QIA/flocsize/

Run from the project root:
    python classification_models_with_val/QIA/QIA_flocsize_regressor.py
"""

import numpy as np
import pandas as pd

from qia_common import (GROUP_COL, PARAM_GRID, RESULTS_ROOT, SPLIT_DIR, load_split, run_regression,
                        write_run_info, write_summary)

TASK = "flocsize"
SPLIT_WORKBOOK = SPLIT_DIR / "flocsizes_train_val_test_split.xlsx"

GENERAL_FEATURES = [
    "n_flocs",
    "total_floc_area_um2",
    "mean_floc_area_um2",
    "median_floc_area_um2",
    "mean_floc_eq_diameter_um",
    "median_floc_eq_diameter_um",
    "mean_floc_crofton_perimeter_um",
    "median_floc_crofton_perimeter_um",
    "mean_major_axis_um",
    "mean_minor_axis_um",
    "fraction_microflocs",
    "eccentricity",
    "aspect_ratio",
    "form_factor",
    "roundness",
    "compactness",
    "dispersed_area_px",
    "fraction_area_dispersed",
]
SIZE_FEATURES = ["n_flocs", "n_small_flocs", "n_medium_flocs", "n_large_flocs", "n_dispersed_flocs"]
COUNT_FEATURES = [f for f in SIZE_FEATURES if f != "n_flocs"]

TARGETS = [
    "Klein (KLEI_VGR_3) [%]",
    "Middelgroot (MIDG_VGR_3) [%]",
    "Groot (GROO_VGR_3) [%]",
    "Gedispergeerd (GEDI_VGR_3) [%]",
]
SHORT_NAMES = ["Klein", "Middelgroot", "Groot", "Gedispergeerd"]


def build_features(df):
    """Per image -> per experiment; counts become within-experiment fractions."""
    df = df.copy()
    df[TARGETS] = df[TARGETS].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=TARGETS)

    agg_dict = {f: "sum" for f in SIZE_FEATURES}
    agg_dict.update({f: "mean" for f in GENERAL_FEATURES if f not in SIZE_FEATURES})
    agg_dict.update({t: "first" for t in TARGETS})
    agg = df.groupby(GROUP_COL, as_index=False).agg(agg_dict)
    agg["mean_n_flocs"] = df.groupby(GROUP_COL)["n_flocs"].mean().reindex(agg[GROUP_COL]).values

    denom = agg["n_flocs"].replace(0, np.nan)
    for f in COUNT_FEATURES:
        agg[f"frac_{f}"] = (agg[f] / denom).fillna(0.0)

    feature_cols = (["mean_n_flocs"] + [f"frac_{f}" for f in COUNT_FEATURES]
                    + [f for f in GENERAL_FEATURES if f != "n_flocs"])
    return agg[feature_cols].astype(float), agg[TARGETS].astype(float), agg[GROUP_COL]


def normalize_to_percentages(y_pred):
    """Clip negatives and rescale rows to 100 %; all-zero rows become uniform."""
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    row_sums = y_pred.sum(axis=1, keepdims=True)
    uniform = np.full_like(y_pred, 100.0 / y_pred.shape[1])
    return np.where(row_sums > 0, y_pred / np.where(row_sums == 0, 1, row_sums) * 100.0, uniform)


if __name__ == "__main__":
    output_dir = RESULTS_ROOT / TASK
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_split(SPLIT_WORKBOOK, list(dict.fromkeys(SIZE_FEATURES + GENERAL_FEATURES)))
    X, y, ids = {}, {}, {}
    for split, df in data.items():
        X[split], y[split], ids[split] = build_features(df)
        y[split].columns = SHORT_NAMES

    results = {"per_experiment": run_regression(
        X, y, ids, SHORT_NAMES, "%", output_dir, postprocess=normalize_to_percentages,
        param_grid=PARAM_GRID, title="QIA feature importance -- floc size distribution")}

    write_run_info(output_dir, task=TASK, split_workbook=str(SPLIT_WORKBOOK),
                   features=list(X["train"].columns), targets=TARGETS, param_grid=PARAM_GRID,
                   selection_metric="validation Total MAE (percentage points, after rescaling to 100%)")
    write_summary(results, output_dir)
