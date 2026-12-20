"""Experiment classification, proportion and regression metrics in fixed target order.

Adapted from the merged MIL ViT pipeline by Nusret (co-author), originally in
data/analysis/mergedModels/.
Source: common/metrics_svi.py (score_predictions, prediction_frame unchanged).
Added: summary_metrics / report_split, which compute the same metrics with the
same names as classification_models_with_val/QIA and .../SegFormer
(summary_metrics.csv, confusion matrices, parity plots).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score,
                             ConfusionMatrixDisplay, mean_absolute_error, r2_score, root_mean_squared_error)


def score_predictions(spec, truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction, dtype=float)
    if not np.isfinite(prediction).all():
        raise ValueError("Predictions contain nonfinite values")
    if spec.kind == "regression":
        if prediction.shape != (len(truth),):
            raise ValueError("Invalid regression prediction dimensions")

        residual = prediction - truth
        return {
            "rmse": float(np.sqrt(np.mean(np.square(residual)))),
            "mae": float(np.mean(np.abs(residual))),
            "bias": float(np.mean(residual)),
            "target_std": float(np.std(truth)),
            "prediction_std": float(np.std(prediction)),
            "r2": float(
                1 - np.sum(np.square(residual)) /
                np.sum(np.square(truth - np.mean(truth)))
            ) if len(truth) > 1 and np.sum(np.square(truth - np.mean(truth))) > 1e-12 else None,
        }

    if prediction.shape != (len(truth), spec.num_outputs):
        raise ValueError("Invalid prediction dimensions")

    if not np.allclose(prediction.sum(1), 1, atol=1e-6) or (prediction < 0).any():
        raise ValueError("Predictions must lie on the probability simplex")
    if spec.kind == "classification":
        prediction = prediction.argmax(1)
        labels = list(range(spec.num_outputs))
        return {
            "macro_f1": float(f1_score(truth, prediction, labels=labels, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(truth, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
            "weighted_f1": float(f1_score(truth, prediction, labels=labels, average="weighted", zero_division=0)),
            "per_class": classification_report(truth, prediction, labels=labels,
                                                target_names=list(spec.names), output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(truth, prediction, labels=labels).tolist(),
            "labels": list(spec.names),
        }
    difference = 100 * (prediction - truth)
    result = {"rmse_pp": float(np.sqrt(np.square(difference).mean())),
              "mae_pp": float(np.abs(difference).mean()), "per_component": {}}
    for i, name in enumerate(spec.names):
        residual = np.square(prediction[:, i] - truth[:, i]).sum()
        total = np.square(truth[:, i] - truth[:, i].mean()).sum()
        result["per_component"][name] = {
            "rmse_pp": float(np.sqrt(np.square(difference[:, i]).mean())),
            "mae_pp": float(np.abs(difference[:, i]).mean()), "bias_pp": float(difference[:, i].mean()),
            "target_std_pp": float(truth[:, i].std() * 100),
            "prediction_std_pp": float(prediction[:, i].std() * 100),
            "r2": float(1 - residual / total) if len(truth) > 1 and total > 1e-12 else None,
        }
    defined = [value["r2"] for value in result["per_component"].values() if value["r2"] is not None]
    result["macro_r2"] = float(np.mean(defined)) if defined else None
    midpoint = (truth + prediction) / 2
    tiny = np.finfo(float).tiny
    def kl(a, b):
        return np.where(a > 0, a * (np.log(a.clip(tiny)) - np.log(b.clip(tiny))), 0).sum(1)
    result["js_divergence"] = float((0.5 * (kl(truth, midpoint) + kl(prediction, midpoint))).mean())
    return result

def prediction_frame(spec, ids, counts, truth, prediction):
    result = {"experiment_id": ids, "num_images": counts}

    if spec.kind == "classification":
        result["label"] = [spec.names[int(i)] for i in truth]
        result["predicted"] = [spec.names[int(i)] for i in prediction.argmax(1)]
        for i, name in enumerate(spec.names):
            result[f"p_{name}"] = prediction[:, i]

    elif spec.kind == "proportions":
        for i, name in enumerate(spec.names):
            result[f"target_{name}"] = truth[:, i]
            result[f"prediction_{name}"] = prediction[:, i]

    elif spec.kind == "regression":
        result["SVI"] = truth
        result["prediction_SVI"] = prediction

    else:
        raise ValueError(f"Unknown target kind: {spec.kind}")

    return pd.DataFrame(result)

# ---------------------------------------------------------------------------
# QIA/SegFormer-style reporting (computed from prediction_frame output)
# ---------------------------------------------------------------------------

def short_name(name):
    """'Klein (KLEI_VGR_3) [%]' -> 'Klein' (same short names as the QIA/SegFormer reports)."""
    return str(name).split(' (')[0].strip()


def _regression_arrays(spec, predictions):
    """Observed and predicted values in reporting units: % for proportions, raw for SVI."""
    if spec.kind == 'proportions':
        truth = predictions[[f'target_{n}' for n in spec.names]].to_numpy(float) * 100
        prediction = predictions[[f'prediction_{n}' for n in spec.names]].to_numpy(float) * 100
        return truth, prediction, [short_name(n) for n in spec.names], '%'
    if spec.kind == 'regression':
        name = spec.names[0]
        truth = predictions[[name]].to_numpy(float)
        prediction = predictions[[f'prediction_{name}']].to_numpy(float)
        return truth, prediction, [name], 'mL/g' if name == 'SVI' else ''
    raise ValueError(f'Not a regression task: {spec.kind}')


def summary_metrics(spec, predictions):
    """One summary row: identical definitions and names to the QIA/SegFormer scripts."""
    if spec.kind == 'classification':
        truth = predictions['label'].map(spec.names.index).to_numpy()
        prediction = predictions['predicted'].map(spec.names.index).to_numpy()
        return {'n': len(truth),
                'accuracy': accuracy_score(truth, prediction),
                'balanced_accuracy': balanced_accuracy_score(truth, prediction),
                'f1_macro': f1_score(truth, prediction, average='macro', zero_division=0),
                'f1_weighted': f1_score(truth, prediction, average='weighted', zero_division=0)}
    truth, prediction, names, _ = _regression_arrays(spec, predictions)
    metrics = {'n': len(truth)}
    if len(names) > 1:
        for i, name in enumerate(names):
            metrics[f'{name}_MAE'] = mean_absolute_error(truth[:, i], prediction[:, i])
            metrics[f'{name}_RMSE'] = root_mean_squared_error(truth[:, i], prediction[:, i])
            metrics[f'{name}_R2'] = r2_score(truth[:, i], prediction[:, i])
    metrics['Total_MAE'] = mean_absolute_error(truth, prediction)
    metrics['Total_RMSE'] = root_mean_squared_error(truth, prediction)   # mean of per-target RMSE, as in QIA
    metrics['Total_R2'] = r2_score(truth, prediction)                    # uniform average over targets
    return metrics


def report_split(spec, predictions, split, output):
    """Confusion matrix + classification report, or parity plot, for one split."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if spec.kind == 'classification':
        labels = list(range(spec.num_outputs))
        truth = predictions['label'].map(spec.names.index).to_numpy()
        prediction = predictions['predicted'].map(spec.names.index).to_numpy()
        pd.DataFrame(classification_report(truth, prediction, labels=labels, target_names=list(spec.names),
                                           zero_division=0, output_dict=True)).T \
            .to_csv(output / f'classification_report_{split}.csv')
        cm = confusion_matrix(truth, prediction, labels=labels)
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(spec.names)) \
            .plot(xticks_rotation=45 if len(labels) > 3 else 0)
        plt.title(f'{split} (n={len(truth)} experiments)')
        plt.tight_layout()
        plt.savefig(output / f'confusion_matrix_{split}.png', dpi=200)
        plt.close()
        return
    truth, prediction, names, unit = _regression_arrays(spec, predictions)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.2), squeeze=False)
    for i, (ax, name) in enumerate(zip(axes[0], names)):
        lo = min(truth[:, i].min(), prediction[:, i].min())
        hi = max(truth[:, i].max(), prediction[:, i].max())
        ax.scatter(truth[:, i], prediction[:, i], s=12, alpha=.6)
        ax.plot([lo, hi], [lo, hi], color='black', linewidth=1)
        ax.set_xlabel(f'Observed {unit}')
        ax.set_ylabel(f'Predicted {unit}')
        ax.set_title(f'{name}\nMAE {mean_absolute_error(truth[:, i], prediction[:, i]):.2f}', fontsize=9)
    fig.suptitle(f'{split} (n={len(truth)} experiments)')
    fig.tight_layout()
    fig.savefig(output / f'parity_{split}.png', dpi=150)
    plt.close(fig)
