"""
Shared code for the QIA random-forest models with a validation split.

Data
    Split workbooks: outputs/data_exploration/train_val_test_splits/*.xlsx
                     (sheets train / validation / test, grouped by order_nr)
    QIA features:    outputs/<run_name>/metrics.xlsx, joined on image_path

Protocol
    1. Every hyper-parameter combination in PARAM_GRID is fitted on `train` and
       scored on `validation` (tuning_results.csv).
    2. The best combination on validation is refitted on `train` (same seed, so
       the identical forest) -- the test set is never used for any choice.
    3. Metrics are reported on train, validation and test (summary_metrics.csv).
       Note: RF train metrics are optimistic by construction (trees have seen
       these samples); compare train vs validation to judge over-fitting.

Outputs
    outputs/model_results/<run_name>/QIA/<task>/
"""

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

N_JOBS = 4  # CPU cap
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = str(N_JOBS)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import ParameterGrid

from config.config import cfg

SPLIT_DIR = PROJECT_ROOT / "outputs" / "data_exploration" / "train_val_test_splits"
RESULTS_ROOT = PROJECT_ROOT / "outputs" / "model_results" / cfg.run_name / "QIA"
METRICS_PATH = PROJECT_ROOT / cfg.metrics_path
SPLITS = ("train", "validation", "test")
GROUP_COL = cfg.split_group_col          # experiment_id
MERGE_COL = cfg.split_merge_col          # image_path
SEED = cfg.seed

# Searched on the validation set. Edit per task script if needed.
PARAM_GRID = {
    "n_estimators": [100, 300, 500, 1000],
    "max_depth": [None, 8, 16],
    "min_samples_leaf": [1, 3, 5, 10],
    "max_features": ["sqrt", 0.5, 1.0],
}


# =============================================================================
# DATA
# =============================================================================

def normalize_image_path(path):
    path = str(path).replace("\\", "/")
    marker = "Aquafin_data_cleaned/"
    return path[path.index(marker):] if marker in path else path


_METRICS_CACHE = {}


def load_metrics():
    """QIA metrics table, one row per image (duplicate image paths carry identical QIA features)."""
    if "df" not in _METRICS_CACHE:
        print(f"Reading QIA metrics: {METRICS_PATH}")
        metrics = pd.read_excel(METRICS_PATH)
        metrics["merge_image_path"] = metrics[MERGE_COL].apply(normalize_image_path)
        n_dup = metrics["merge_image_path"].duplicated().sum()
        if n_dup:
            print(f"Dropping {n_dup} duplicate image rows from the metrics table")
        _METRICS_CACHE["df"] = metrics.drop_duplicates("merge_image_path").reset_index(drop=True)
    return _METRICS_CACHE["df"]


def load_split(workbook, feature_cols):
    """
    Returns {"train": df, "validation": df, "test": df}: the split sheets joined
    (inner) with the QIA features of each image.
    """
    workbook = Path(workbook)
    metrics = load_metrics()
    missing = [c for c in feature_cols if c not in metrics.columns]
    if missing:
        raise KeyError(f"Features missing from metrics table: {missing}")

    data = {}
    for split in SPLITS:
        sheet = pd.read_excel(workbook, sheet_name=split)
        sheet["merge_image_path"] = sheet[MERGE_COL].apply(normalize_image_path)
        df = sheet.merge(metrics[["merge_image_path", *feature_cols]], on="merge_image_path", how="inner")
        print(f"{split:<10}: {len(sheet):>5} images in split -> {len(df):>5} matched to metrics "
              f"({df[GROUP_COL].nunique()} experiments)")
        data[split] = df

    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            if not set(data[a][GROUP_COL]).isdisjoint(data[b][GROUP_COL]):
                raise ValueError(f"{a}/{b} share experiments -- split workbook is not group-disjoint")
    return data


def class_names_from_split(data):
    """label_id -> label mapping taken from the split workbook itself."""
    pairs = pd.concat([d[["label_id", "label"]] for d in data.values()]).drop_duplicates()
    if pairs["label_id"].duplicated().any() or pairs["label"].duplicated().any():
        raise ValueError(f"Inconsistent label/label_id mapping in split workbook:\n{pairs}")
    pairs = pairs.sort_values("label_id")
    if list(pairs["label_id"]) != list(range(len(pairs))):
        raise ValueError(f"label_id must be 0..K-1, got {list(pairs['label_id'])}")
    return list(pairs["label"])


def aggregate_per_experiment(df, feature_cols, target_cols):
    agg = {f: "mean" for f in feature_cols}
    agg.update({t: "first" for t in target_cols})
    return df.groupby(GROUP_COL, as_index=False).agg(agg)


# =============================================================================
# TUNING
# =============================================================================

def tune(make_model, fit_and_score, param_grid, higher_is_better, output_dir, prefix):
    """
    Fit every combination on train, score on validation; return the best params.

    fit_and_score(model) -> (train_score, val_score)
    Ties on the validation score go to the simpler/cheaper model
    (fewer trees, larger leaves, shallower trees).
    """
    rows = []
    grid = list(ParameterGrid(param_grid))
    print(f"\nTuning {len(grid)} combinations on the validation set...")
    for i, params in enumerate(grid, 1):
        train_score, val_score = fit_and_score(make_model(params))
        rows.append({**params, "train_score": train_score, "val_score": val_score})
        if i % 20 == 0 or i == len(grid):
            print(f"  {i}/{len(grid)} done")

    results = pd.DataFrame(rows)
    results["_depth"] = results["max_depth"].fillna(10**6)
    results = results.sort_values(
        ["val_score", "n_estimators", "min_samples_leaf", "_depth"],
        ascending=[not higher_is_better, True, False, True],
    ).drop(columns="_depth").reset_index(drop=True)
    results.to_csv(output_dir / f"{prefix}tuning_results.csv", index=False)

    best = results.iloc[0]
    best_params = {k: _py(best[k]) for k in param_grid}
    print("\nTop 5 on validation:")
    print(results.head(5).to_string(index=False))
    print(f"Selected: {best_params}")
    with open(output_dir / f"{prefix}best_params.json", "w") as f:
        json.dump({"params": best_params, "val_score": float(best["val_score"]),
                   "train_score": float(best["train_score"])}, f, indent=2)
    return best_params


def _py(value):
    """numpy/pandas scalar -> plain python (for json and sklearn)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return int(value) if float(value).is_integer() and value > 1 else float(value)
    return value


def rf_classifier(params):
    return RandomForestClassifier(**params, class_weight="balanced_subsample",
                                  random_state=SEED, n_jobs=N_JOBS)


def rf_regressor(params):
    return RandomForestRegressor(**params, random_state=SEED, n_jobs=N_JOBS)


# =============================================================================
# REPORTING
# =============================================================================

def classification_metrics(y_true, y_pred):
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def report_classification(y_true, y_pred, class_names, display_names, split, output_dir, prefix):
    labels = list(range(len(class_names)))
    metrics = classification_metrics(y_true, y_pred)
    print(f"\n---- {prefix}{split}: acc {metrics['accuracy']:.3f} | bal acc "
          f"{metrics['balanced_accuracy']:.3f} | macro F1 {metrics['f1_macro']:.3f} | "
          f"weighted F1 {metrics['f1_weighted']:.3f} (n={metrics['n']})")
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                   zero_division=0, output_dict=True)
    pd.DataFrame(report).T.to_csv(output_dir / f"{prefix}classification_report_{split}.csv")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_names)
    disp.plot(xticks_rotation=45 if len(labels) > 3 else 0)
    plt.title(f"{split} (n={len(y_true)} experiments)")
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}confusion_matrix_{split}.png", dpi=200)
    plt.close()
    return metrics


def regression_metrics(y_true, y_pred, target_names):
    y_true = np.asarray(y_true, dtype=float).reshape(len(y_true), -1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(len(y_pred), -1)
    metrics = {"n": len(y_true)}
    if len(target_names) > 1:
        for i, name in enumerate(target_names):
            metrics[f"{name}_MAE"] = mean_absolute_error(y_true[:, i], y_pred[:, i])
            metrics[f"{name}_RMSE"] = root_mean_squared_error(y_true[:, i], y_pred[:, i])
            metrics[f"{name}_R2"] = r2_score(y_true[:, i], y_pred[:, i])
    metrics["Total_MAE"] = mean_absolute_error(y_true, y_pred)
    metrics["Total_RMSE"] = root_mean_squared_error(y_true, y_pred)
    metrics["Total_R2"] = r2_score(y_true, y_pred)  # uniform average over targets
    return metrics


def parity_plot(y_true, y_pred, target_names, unit, split, output_dir, prefix):
    y_true = np.asarray(y_true, dtype=float).reshape(len(y_true), -1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(len(y_pred), -1)
    k = len(target_names)
    fig, axes = plt.subplots(1, k, figsize=(4.2 * k, 4.2), squeeze=False)
    for i, (ax, name) in enumerate(zip(axes[0], target_names)):
        lo = min(y_true[:, i].min(), y_pred[:, i].min())
        hi = max(y_true[:, i].max(), y_pred[:, i].max())
        ax.scatter(y_true[:, i], y_pred[:, i], s=12, alpha=0.6)
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
        ax.set_xlabel(f"Observed {unit}")
        ax.set_ylabel(f"Predicted {unit}")
        ax.set_title(f"{name}\nMAE {mean_absolute_error(y_true[:, i], y_pred[:, i]):.2f}", fontsize=9)
    fig.suptitle(f"{split} (n={len(y_true)} experiments)")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}parity_{split}.png", dpi=150)
    plt.close(fig)


def save_feature_importance(model, feature_cols, title, output_dir, prefix):
    importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    importance.to_csv(output_dir / f"{prefix}feature_importance.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(importance))))
    importance.iloc[::-1].plot.barh(ax=ax)
    ax.set_xlabel("Mean decrease in impurity")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}feature_importance.png", dpi=150)
    plt.close(fig)
    print("\nFeature importance (top 10):")
    print(importance.head(10).round(4).to_string())


def write_summary(results, output_dir):
    """results: {variant: {split: metrics_dict}} -> summary_metrics.csv"""
    rows = [{"variant": v, "split": s, **m} for v, per_split in results.items() for s, m in per_split.items()]
    summary = pd.DataFrame(rows).set_index(["variant", "split"])
    summary.to_csv(output_dir / "summary_metrics.csv")
    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(summary.round(3).to_string())
    print(f"\nSaved to {output_dir}")
    return summary


def write_run_info(output_dir, **info):
    info = {"run_name": cfg.run_name, "metrics_path": str(METRICS_PATH), "seed": SEED,
            "param_grid": PARAM_GRID, **info}
    with open(output_dir / "run_info.json", "w") as f:
        json.dump(info, f, indent=2, default=str)


# =============================================================================
# CLASSIFICATION PIPELINE (filament abundance / filament effect / floc structure)
# =============================================================================

def run_per_experiment_classifier(data, features, class_names, display_names, output_dir,
                                  param_grid=PARAM_GRID):
    """Features mean-aggregated per experiment, one sample per experiment."""
    prefix = "per_experiment_"
    agg = {s: aggregate_per_experiment(d, features, ["label_id"]) for s, d in data.items()}
    X = {s: a[features] for s, a in agg.items()}
    y = {s: a["label_id"].astype(int) for s, a in agg.items()}

    def fit_and_score(model):
        model.fit(X["train"], y["train"])
        return (f1_score(y["train"], model.predict(X["train"]), average="macro"),
                f1_score(y["validation"], model.predict(X["validation"]), average="macro"))

    best = tune(rf_classifier, fit_and_score, param_grid, True, output_dir, prefix)
    model = rf_classifier(best).fit(X["train"], y["train"])

    results, predictions = {}, []
    for split in SPLITS:
        pred = model.predict(X[split])
        proba = model.predict_proba(X[split])
        results[split] = report_classification(y[split], pred, class_names, display_names,
                                               split, output_dir, prefix)
        out = pd.DataFrame({GROUP_COL: agg[split][GROUP_COL], "split": split,
                            "true": [class_names[i] for i in y[split]],
                            "predicted": [class_names[i] for i in pred]})
        for k, name in enumerate(class_names):
            out[f"p_{name}"] = proba[:, k]
        predictions.append(out)
    pd.concat(predictions).to_csv(output_dir / f"{prefix}predictions.csv", index=False)
    save_feature_importance(model, features, "QIA feature importance (per experiment)", output_dir, prefix)
    return results


CLASSIFICATION_VARIANTS = {
    "per_experiment": run_per_experiment_classifier,
}


def run_classification_task(task, workbook, features, variants, display_names=None, param_grid=PARAM_GRID):
    output_dir = RESULTS_ROOT / task
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_split(workbook, features)
    class_names = class_names_from_split(data)
    display_names = display_names or class_names
    print(f"Classes (label_id order): {class_names}")

    results = {}
    for variant in variants:
        print("\n" + "#" * 70 + f"\n# {task} -- {variant}\n" + "#" * 70)
        results[variant] = CLASSIFICATION_VARIANTS[variant](
            data, features, class_names, display_names, output_dir, param_grid)

    write_run_info(output_dir, task=task, split_workbook=str(workbook), features=features, param_grid=param_grid,
                   class_names=class_names, variants=variants, selection_metric="validation macro F1")
    return write_summary(results, output_dir)


# =============================================================================
# REGRESSION PIPELINE (floc size composition / SVI)
# =============================================================================

def run_regression(X, y, ids, target_names, unit, output_dir, prefix="per_experiment_",
                   postprocess=None, param_grid=PARAM_GRID, title="QIA feature importance"):
    """
    X, y, ids: dicts keyed by split. Tuned on validation Total_MAE (after `postprocess`).
    Returns {split: metrics}.
    """
    postprocess = postprocess or (lambda p: p)

    def predict(model, split):
        return postprocess(model.predict(X[split]))

    def fit_and_score(model):
        model.fit(X["train"], y["train"])
        return (mean_absolute_error(y["train"], predict(model, "train")),
                mean_absolute_error(y["validation"], predict(model, "validation")))

    best = tune(rf_regressor, fit_and_score, param_grid, False, output_dir, prefix)
    model = rf_regressor(best).fit(X["train"], y["train"])

    results, predictions = {}, []
    for split in SPLITS:
        pred = predict(model, split)
        results[split] = regression_metrics(y[split], pred, target_names)
        print(f"\n---- {prefix}{split}: MAE {results[split]['Total_MAE']:.2f} {unit} | RMSE "
              f"{results[split]['Total_RMSE']:.2f} | R2 {results[split]['Total_R2']:.3f} (n={len(pred)})")
        parity_plot(y[split], pred, target_names, unit, split, output_dir, prefix)
        true_arr = np.asarray(y[split], dtype=float).reshape(len(pred), -1)
        pred_arr = np.asarray(pred, dtype=float).reshape(len(pred), -1)
        out = pd.DataFrame({GROUP_COL: np.asarray(ids[split]), "split": split})
        for i, name in enumerate(target_names):
            out[f"true_{name}"] = true_arr[:, i]
            out[f"pred_{name}"] = pred_arr[:, i]
        predictions.append(out)
    pd.concat(predictions).to_csv(output_dir / f"{prefix}predictions.csv", index=False)
    save_feature_importance(model, list(X["train"].columns), title, output_dir, prefix)
    return results
