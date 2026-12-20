"""
Shared code for the SegFormer-backbone MIL models with a validation split.

Model
    Every experiment is a bag of images. Each image is encoded by the (frozen)
    SegFormer MiT encoder, global-average-pooled, the per-image embeddings are
    pooled over the bag (mean / max / gated attention) and a small MLP head
    predicts the experiment-level target.

Data
    Split workbooks: outputs/data_exploration/train_val_test_splits/*.xlsx
                     (sheets train / validation / test, grouped by experiment_id)

Protocol
    1. Train on `train` for a fixed number of epochs.
    2. After every epoch the model is scored on `validation`; the epoch with the
       best validation score is kept (best_model.pt). The test set is never
       looked at during training or for any choice.
    3. The selected model is evaluated on train, validation and test
       (summary_metrics.csv). All three use the deterministic eval transform
       (centre crop, no augmentation). Train metrics are optimistic by
       construction; compare train vs validation to judge over-fitting.

Outputs
    outputs/model_results/<run_name>/SegFormer/<task>/
"""

import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import cfg as global_cfg  # must be imported first -- sets CPU thread env vars

N_THREADS = 4  # CPU cap
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = str(N_THREADS)

import albumentations as A
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from PIL import Image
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
from torch.utils.data import DataLoader, Dataset

SPLIT_DIR = PROJECT_ROOT / "outputs" / "data_exploration" / "train_val_test_splits"
RESULTS_ROOT = PROJECT_ROOT / "outputs" / "model_results" / global_cfg.run_name / "SegFormer"
SPLITS = ("train", "validation", "test")
GROUP_COL = global_cfg.split_group_col  # experiment_id


# =============================================================================
# CONFIG
# =============================================================================

@dataclass
class Config:
    """Training settings shared by all tasks (defaults = the original scripts)."""
    seg_checkpoint_path: str = str(PROJECT_ROOT / global_cfg.seg_checkpoint_path)
    norm_mean: tuple = global_cfg.norm_mean
    norm_std: tuple = global_cfg.norm_std
    image_size: int = global_cfg.tile_size
    seed: int = global_cfg.seed
    gpu_id: int = global_cfg.gpu_id
    num_threads: int = N_THREADS

    freeze_encoder: bool = True           # False = fine-tune everything end-to-end
    mil_arch: str = "mean"                # mean, max, attention
    attention_hidden_dim: int = 128
    chunk_size: int = 4                   # images encoded per forward-pass chunk
    batch_size: int = 4                   # experiments per gradient-accumulation step
    epochs: int = 30
    num_workers: int = 2
    lr: float = 1e-4
    weight_decay: float = 1e-5
    hidden_dim: int = 256
    dropout: float = 0.2
    extra: dict = field(default_factory=dict)


# =============================================================================
# MODEL
# =============================================================================

class MeanPooling(nn.Module):
    def forward(self, embeddings):
        return embeddings.mean(dim=0)


class MaxPooling(nn.Module):
    def forward(self, embeddings):
        return embeddings.max(dim=0).values


class AttentionPooling(nn.Module):
    """Gated attention MIL pooling: a_i = softmax(w^T [tanh(V h_i) * sigmoid(U h_i)])."""

    def __init__(self, input_dim, attention_hidden_dim):
        super().__init__()
        self.attention_V = nn.Sequential(nn.Linear(input_dim, attention_hidden_dim), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(input_dim, attention_hidden_dim), nn.Sigmoid())
        self.attention_weights = nn.Linear(attention_hidden_dim, 1)

    def forward(self, embeddings):
        scores = self.attention_weights(self.attention_V(embeddings) * self.attention_U(embeddings))
        attention = torch.softmax(scores, dim=0)
        return torch.sum(attention * embeddings, dim=0)


class ExperimentMIL(nn.Module):
    """
    Bag of images -> n_outputs.
    output="logits":      raw outputs (classification, or scalar regression)
    output="composition": softmax * 100, so predictions are >= 0 and sum to 100 %
    """

    def __init__(self, encoder, n_outputs, cfg: Config, output="logits"):
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = cfg.freeze_encoder
        self.chunk_size = cfg.chunk_size
        self.output = output

        if self.freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

        feat_channels = self.encoder.out_channels[-1]
        self.pool = nn.AdaptiveAvgPool2d(1)

        arch = cfg.mil_arch.lower()
        if arch == "mean":
            self.aggregate = MeanPooling()
        elif arch == "max":
            self.aggregate = MaxPooling()
        elif arch == "attention":
            self.aggregate = AttentionPooling(feat_channels, cfg.attention_hidden_dim)
        else:
            raise ValueError(f"Unknown MIL pooling '{cfg.mil_arch}'. Choose from: mean, max, attention.")

        self.head = nn.Sequential(
            nn.LayerNorm(feat_channels),
            nn.Dropout(cfg.dropout),
            nn.Linear(feat_channels, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, n_outputs),
        )

    def _encode_chunks(self, images):
        embeddings = []
        for chunk in images.split(self.chunk_size):
            last = self.encoder(chunk)[-1]
            embeddings.append(self.pool(last).flatten(1))
        return torch.cat(embeddings, dim=0)

    def encode_bag(self, images):
        if self.freeze_encoder:
            with torch.no_grad():
                return self._encode_chunks(images)
        return self._encode_chunks(images)

    def forward(self, images):
        out = self.head(self.aggregate(self.encode_bag(images)))
        if self.output == "composition":
            return torch.softmax(out, dim=-1) * 100.0
        return out

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self


def load_pretrained_encoder(checkpoint_path, device):
    seg_model = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(seg_model, nn.Module):
        raise TypeError(f"Expected a whole nn.Module at {checkpoint_path}, got {type(seg_model)}.")
    if not hasattr(seg_model, "encoder"):
        raise AttributeError("Loaded model has no `.encoder` attribute (expected an smp.Segformer).")
    encoder = seg_model.encoder
    del seg_model
    return encoder


# =============================================================================
# DATA
# =============================================================================

def resolve_image_path(row):
    """Prefer resolved_image_path (server-local); fall back to image_path."""
    for key in ("resolved_image_path", "image_path"):
        value = row.get(key)
        if value is None or pd.isna(value):
            continue
        candidate = Path(str(value))
        if candidate.is_file():
            return candidate
    return None


def build_bags(df, target_fn, split):
    """
    Group a split sheet by experiment into bags:
    [{"experiment_id": str, "target": ..., "paths": [Path, ...]}, ...]
    target_fn(group_df) -> target of that experiment.
    Missing images are dropped; an experiment is dropped only if none are on disk.
    """
    bags, n_missing = [], 0
    for exp_id, group_df in df.groupby(GROUP_COL, sort=True):
        paths = group_df.apply(resolve_image_path, axis=1)
        n_missing += int(paths.isna().sum())
        paths = paths.dropna().tolist()
        if not paths:
            print(f"Warning: {split} experiment {exp_id} has no images on disk, skipping")
            continue
        bags.append({"experiment_id": str(exp_id), "target": target_fn(group_df), "paths": paths})
    if n_missing:
        print(f"Warning: {split}: {n_missing} image(s) not found on disk were dropped")
    return bags


def load_split_sheets(workbook):
    """{"train": df, "validation": df, "test": df}, verified group-disjoint."""
    data = {split: pd.read_excel(workbook, sheet_name=split) for split in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            if not set(data[a][GROUP_COL]).isdisjoint(data[b][GROUP_COL]):
                raise ValueError(f"{a}/{b} share experiments -- split workbook is not group-disjoint")
    return data


def print_bag_sizes(bags):
    for split, b in bags.items():
        sizes = [len(g["paths"]) for g in b]
        print(f"{split:<10}: {len(b):>5} experiments, bag size min/mean/max = "
              f"{min(sizes)}/{np.mean(sizes):.1f}/{max(sizes)}")


class ExperimentDataset(Dataset):
    def __init__(self, bags, transform):
        self.bags = bags
        self.transform = transform

    def __len__(self):
        return len(self.bags)

    def __getitem__(self, idx):
        bag = self.bags[idx]
        images = [self.transform(image=np.array(Image.open(p).convert("RGB")))["image"] for p in bag["paths"]]
        return torch.stack(images), bag["target"], bag["experiment_id"]


def collate_experiments(batch):
    """Bag sizes vary, so images stay a list of (n_images, C, H, W) tensors."""
    return [b[0] for b in batch], [b[1] for b in batch], [b[2] for b in batch]


def build_transforms(cfg: Config):
    train_tf = A.Compose([
        A.PadIfNeeded(min_height=cfg.image_size, min_width=cfg.image_size),
        A.RandomCrop(height=cfg.image_size, width=cfg.image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Normalize(mean=cfg.norm_mean, std=cfg.norm_std),
        ToTensorV2(),
    ])
    eval_tf = A.Compose([
        A.PadIfNeeded(min_height=cfg.image_size, min_width=cfg.image_size),
        A.CenterCrop(height=cfg.image_size, width=cfg.image_size),
        A.Normalize(mean=cfg.norm_mean, std=cfg.norm_std),
        ToTensorV2(),
    ])
    return train_tf, eval_tf


def _seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(bags, transform, cfg: Config, shuffle):
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    return DataLoader(ExperimentDataset(bags, transform), batch_size=cfg.batch_size, shuffle=shuffle,
                      num_workers=cfg.num_workers, collate_fn=collate_experiments,
                      worker_init_fn=_seed_worker, generator=generator)


# =============================================================================
# METRICS (same definitions and names as classification_models_with_val/QIA)
# =============================================================================

def classification_metrics(y_true, y_pred):
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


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


# =============================================================================
# TASKS
# =============================================================================

class ClassificationTask:
    """Integer label per experiment (label_id of the split workbook)."""
    kind = "classification"
    selection_metric = "f1_macro"
    higher_is_better = True

    def __init__(self, name, workbook, display_names=None):
        self.name = name
        self.workbook = Path(workbook)
        self.display_names = display_names
        self.class_names = None

    def load(self):
        data = load_split_sheets(self.workbook)
        pairs = pd.concat([d[["label_id", "label"]] for d in data.values()]).drop_duplicates()
        if pairs["label_id"].duplicated().any() or pairs["label"].duplicated().any():
            raise ValueError(f"Inconsistent label/label_id mapping in split workbook:\n{pairs}")
        pairs = pairs.sort_values("label_id")
        if list(pairs["label_id"]) != list(range(len(pairs))):
            raise ValueError(f"label_id must be 0..K-1, got {list(pairs['label_id'])}")
        self.class_names = list(pairs["label"])
        self.display_names = self.display_names or self.class_names
        print(f"Classes (label_id order): {self.class_names}")

        def target_fn(g):
            labels = g["label_id"].unique()
            if len(labels) != 1:
                raise ValueError(f"Inconsistent label within experiment {g[GROUP_COL].iloc[0]}: {labels}")
            return int(labels[0])

        bags = {s: build_bags(data[s], target_fn, s) for s in SPLITS}
        print_bag_sizes(bags)
        table = pd.DataFrame({s: pd.Series([b["target"] for b in bags[s]]).value_counts() for s in SPLITS})
        table = table.reindex(range(len(self.class_names))).fillna(0).astype(int)
        table.index = self.class_names
        print("\nExperiments per class:\n" + table.to_string())
        return bags

    n_outputs = property(lambda self: len(self.class_names))
    output = "logits"

    def criterion(self):
        return nn.CrossEntropyLoss()

    def loss(self, criterion, out, target, device):
        return criterion(out.unsqueeze(0), torch.tensor([target], device=device))

    def postprocess(self, out):
        return torch.softmax(out, dim=-1).cpu().numpy()   # class probabilities

    def metrics(self, targets, outputs):
        return classification_metrics(np.asarray(targets), np.asarray(outputs).argmax(axis=1))

    def report(self, split, ids, targets, outputs, output_dir):
        y_true = np.asarray(targets)
        probs = np.asarray(outputs)
        y_pred = probs.argmax(axis=1)
        labels = list(range(len(self.class_names)))
        pd.DataFrame(classification_report(y_true, y_pred, labels=labels, target_names=self.class_names,
                                           zero_division=0, output_dict=True)).T \
            .to_csv(output_dir / f"classification_report_{split}.csv")
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=self.display_names) \
            .plot(xticks_rotation=45 if len(labels) > 3 else 0)
        plt.title(f"{split} (n={len(y_true)} experiments)")
        plt.tight_layout()
        plt.savefig(output_dir / f"confusion_matrix_{split}.png", dpi=200)
        plt.close()

        out = pd.DataFrame({GROUP_COL: ids, "split": split,
                            "true_label": [self.class_names[i] for i in y_true],
                            "pred_label": [self.class_names[i] for i in y_pred],
                            "true_label_id": y_true, "pred_label_id": y_pred})
        for i, name in enumerate(self.class_names):
            out[f"prob_{name}"] = probs[:, i]
        return out

    def describe(self, m):
        return (f"acc {m['accuracy']:.3f} | bal acc {m['balanced_accuracy']:.3f} | "
                f"macro F1 {m['f1_macro']:.3f} | weighted F1 {m['f1_weighted']:.3f}")

    def info(self):
        return {"class_names": self.class_names, "display_names": self.display_names}


class RegressionTask:
    """
    One or more continuous targets per experiment.
    composition=True: targets are percentages summing to 100; the model ends in
    softmax * 100.
    """
    kind = "regression"
    selection_metric = "Total_MAE"
    higher_is_better = False

    def __init__(self, name, workbook, target_cols, target_names, unit, composition=False):
        self.name = name
        self.workbook = Path(workbook)
        self.target_cols = list(target_cols)
        self.target_names = list(target_names)
        self.unit = unit
        self.output = "composition" if composition else "logits"

    n_outputs = property(lambda self: len(self.target_cols))

    def load(self):
        data = load_split_sheets(self.workbook)
        for split, df in data.items():
            df[self.target_cols] = df[self.target_cols].apply(pd.to_numeric, errors="coerce")
            n_before = len(df)
            data[split] = df.dropna(subset=self.target_cols)
            if len(data[split]) < n_before:
                print(f"Warning: {split}: dropped {n_before - len(data[split])} rows with a missing target")

        def target_fn(g):
            values = g[self.target_cols].drop_duplicates()
            if len(values) > 1:
                print(f"Warning: experiment {g[GROUP_COL].iloc[0]} has {len(values)} different targets, "
                      f"using their mean")
            return values.mean().to_numpy(dtype=np.float32)

        bags = {s: build_bags(data[s], target_fn, s) for s in SPLITS}
        print_bag_sizes(bags)
        for split in SPLITS:
            t = np.stack([b["target"] for b in bags[split]])
            desc = " | ".join(f"{n} {t[:, i].mean():.1f} ± {t[:, i].std():.1f}"
                              for i, n in enumerate(self.target_names))
            print(f"{split:<10} target ({self.unit}): {desc}")
        return bags

    def criterion(self):
        return nn.MSELoss()

    def loss(self, criterion, out, target, device):
        return criterion(out, torch.as_tensor(target, dtype=torch.float32, device=device))

    def postprocess(self, out):
        return out.cpu().numpy().astype(float)

    def metrics(self, targets, outputs):
        return regression_metrics(np.stack(targets), np.stack(outputs), self.target_names)

    def report(self, split, ids, targets, outputs, output_dir):
        y_true = np.stack(targets).reshape(len(ids), -1)
        y_pred = np.stack(outputs).reshape(len(ids), -1)
        k = len(self.target_names)
        fig, axes = plt.subplots(1, k, figsize=(4.2 * k, 4.2), squeeze=False)
        for i, (ax, name) in enumerate(zip(axes[0], self.target_names)):
            lo = min(y_true[:, i].min(), y_pred[:, i].min())
            hi = max(y_true[:, i].max(), y_pred[:, i].max())
            ax.scatter(y_true[:, i], y_pred[:, i], s=12, alpha=0.6)
            ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
            ax.set_xlabel(f"Observed {self.unit}")
            ax.set_ylabel(f"Predicted {self.unit}")
            ax.set_title(f"{name}\nMAE {mean_absolute_error(y_true[:, i], y_pred[:, i]):.2f}", fontsize=9)
        fig.suptitle(f"{split} (n={len(y_true)} experiments)")
        fig.tight_layout()
        fig.savefig(output_dir / f"parity_{split}.png", dpi=150)
        plt.close(fig)

        out = pd.DataFrame({GROUP_COL: ids, "split": split})
        for i, name in enumerate(self.target_names):
            out[f"true_{name}"] = y_true[:, i]
            out[f"pred_{name}"] = y_pred[:, i]
        return out

    def describe(self, m):
        return f"MAE {m['Total_MAE']:.2f} {self.unit} | RMSE {m['Total_RMSE']:.2f} | R2 {m['Total_R2']:.3f}"

    def info(self):
        return {"target_cols": self.target_cols, "target_names": self.target_names, "unit": self.unit,
                "output": self.output}


# =============================================================================
# TRAIN / EVALUATE
# =============================================================================

def predict(model, loader, task, device):
    """-> experiment ids, targets, postprocessed outputs (all lists, loader order)."""
    model.eval()
    ids, targets, outputs = [], [], []
    with torch.no_grad():
        for images_list, batch_targets, batch_ids in loader:
            for images, target, exp_id in zip(images_list, batch_targets, batch_ids):
                outputs.append(task.postprocess(model(images.to(device))))
                targets.append(target)
                ids.append(exp_id)
    return ids, targets, outputs


def plot_history(history, task, output_dir, best_epoch):
    metric = task.selection_metric
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(history["epoch"], history["train_loss"], label="train loss")
    ax1.plot(history["epoch"], history["val_loss"], label="validation loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel(type(task.criterion()).__name__)
    ax1.legend()
    ax2.plot(history["epoch"], history[f"val_{metric}"])
    ax2.set_xlabel("epoch")
    ax2.set_ylabel(f"validation {metric}")
    for ax in (ax1, ax2):
        ax.axvline(best_epoch, color="grey", linestyle="--", linewidth=1)
    fig.suptitle(f"{task.name}: best epoch {best_epoch} (validation {metric})")
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def run_task(task, cfg: Config):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.num_threads)
    if torch.cuda.is_available():
        torch.cuda.set_device(cfg.gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = RESULTS_ROOT / task.name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Task {task.name} | split workbook {task.workbook}\nOutput: {output_dir}")

    bags = task.load()
    train_tf, eval_tf = build_transforms(cfg)
    train_loader = make_loader(bags["train"], train_tf, cfg, shuffle=True)
    eval_loaders = {s: make_loader(bags[s], eval_tf, cfg, shuffle=False) for s in SPLITS}

    encoder = load_pretrained_encoder(cfg.seg_checkpoint_path, device)
    model = ExperimentMIL(encoder, task.n_outputs, cfg, output=task.output).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable):,} / "
          f"{sum(p.numel() for p in model.parameters()):,}")

    criterion = task.criterion()
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    metric = task.selection_metric
    sign = 1 if task.higher_is_better else -1
    best_score, best_epoch, rows = -np.inf, None, []

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for images_list, targets, _ in train_loader:
            optimizer.zero_grad()
            for images, target in zip(images_list, targets):
                loss = task.loss(criterion, model(images.to(device)), target, device)
                (loss / len(images_list)).backward()
                total_loss += loss.item()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        train_loss = total_loss / len(bags["train"])

        # validation only -- the test set is not touched during training
        model.eval()
        val_loss, val_targets, val_outputs = 0.0, [], []
        with torch.no_grad():
            for images_list, targets, _ in eval_loaders["validation"]:
                for images, target in zip(images_list, targets):
                    out = model(images.to(device))
                    val_loss += task.loss(criterion, out, target, device).item()
                    val_targets.append(target)
                    val_outputs.append(task.postprocess(out))
        val_loss /= len(bags["validation"])
        val_metrics = task.metrics(val_targets, val_outputs)

        score = val_metrics[metric]
        is_best = sign * score > best_score
        if is_best:
            best_score, best_epoch = sign * score, epoch
            torch.save(model.state_dict(), output_dir / "best_model.pt")

        rows.append({"epoch": epoch, "lr": lr, "train_loss": train_loss, "val_loss": val_loss,
                     **{f"val_{k}": v for k, v in val_metrics.items() if k != "n"}, "is_best": is_best})
        pd.DataFrame(rows).to_csv(output_dir / "history.csv", index=False)
        print(f"Epoch {epoch:03d}/{cfg.epochs} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
              f"val {task.describe(val_metrics)}{'  *' if is_best else ''} ({time.time() - t0:.0f}s)")

    history = pd.DataFrame(rows)
    plot_history(history, task, output_dir, best_epoch)
    best_val = sign * best_score
    print(f"\nSelected epoch {best_epoch} (validation {metric} {best_val:.4f})")
    with open(output_dir / "best_epoch.json", "w") as f:
        json.dump({"epoch": best_epoch, "selection_metric": f"validation {metric}",
                   "val_score": float(best_val)}, f, indent=2)

    # final evaluation of the selected epoch on all splits
    model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device))
    results, predictions = {}, []
    for split in SPLITS:
        ids, targets, outputs = predict(model, eval_loaders[split], task, device)
        results[split] = task.metrics(targets, outputs)
        print(f"---- {split}: {task.describe(results[split])} (n={len(ids)})")
        predictions.append(task.report(split, ids, targets, outputs, output_dir))
    pd.concat(predictions).to_csv(output_dir / "predictions.csv", index=False)

    variant = f"mil_{cfg.mil_arch}"
    rows = [{"variant": variant, "split": s, **m} for s, m in results.items()]
    summary = pd.DataFrame(rows).set_index(["variant", "split"])
    summary.to_csv(output_dir / "summary_metrics.csv")
    print("\n" + "=" * 70 + "\nSUMMARY\n" + "=" * 70)
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(summary.round(3).to_string())

    info = {"run_name": global_cfg.run_name, "task": task.name, "split_workbook": str(task.workbook),
            "best_epoch": best_epoch, "selection_metric": f"validation {metric}",
            "n_experiments": {s: len(bags[s]) for s in SPLITS}, **task.info(), "config": asdict(cfg)}
    with open(output_dir / "run_info.json", "w") as f:
        json.dump(info, f, indent=2, default=str)
    print(f"\nSaved to {output_dir}")
    return summary
