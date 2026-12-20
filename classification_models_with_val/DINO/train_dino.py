#!/usr/bin/env python3
"""Train the DINO bag network on cached DINO embeddings with a train/validation/test split.

Adapted from the merged DINO pipeline by Nusret (co-author), originally in
data/analysis/mergedModels/DINO/train_dino_svi.py. Bag network, map
augmentation, loss, optimizer, schedule and early stopping are unchanged
(make_loss and run_epoch are copied as is). Changes:
  * no feature extraction: the frozen DINO embeddings are read from the
    existing cache by image path (dino_features.py), for the head chosen per task;
  * a validation sheet is required: the epoch (and early stopping) is chosen on
    validation, and test is evaluated once with the selected weights;
  * the selected model is also evaluated on train (no map augmentation), so
    train/validation/test are comparable;
  * floc size and SVI select on MAE (pp / mL/g) instead of RMSE;
  * summary_metrics.csv, predictions, confusion matrices / parity plots in the
    same format as ../QIA, ../SegFormer and ../ViT_MIL;
  * --task picks the workbook, head and cache file of one of the five tasks.

The DINO head per task is chosen by hand (from the attention maps) and pinned
in TASKS below, together with the cache file that holds that head.

Run from the project root, e.g.:
    CUDA_VISIBLE_DEVICES=3 taskset -c 0-3 python classification_models_with_val/DINO/train_dino.py --task flocsize
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ViT_MIL"))
from mil_metrics import prediction_frame, report_split, score_predictions, summary_metrics
from mil_utils import atomic_save, file_hash, seed_all, write_json

from dino_data import Bags, collate_bags, load_workbook
from dino_features import DEFAULT_CACHE_DIR, find_complete_caches, load_cached_features
from dino_model import DINOGroupModel, FIXED_DESIGN, Recipe, design_hash, parse_head

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = PROJECT_ROOT / "outputs" / "data_exploration" / "train_val_test_splits"
RESULTS_ROOT = PROJECT_ROOT / "outputs" / "model_results" / "DINO"

# Head chosen by hand per task (attention maps); cache = the existing file with that head.
TASKS = {
    "filament_abundance": {"workbook": "filamentabundance_train_val_test_split_majority.xlsx", "head": 1,
                           "cache": "dino_1_835c63c6bfe6998ffdc88b611e3eed846341c02acfae81b743b83bad6033d0d0.pt"},
    "filament_effect": {"workbook": "filamenteffect_train_val_test_split.xlsx", "head": 5,
                        "cache": "dino_5_648d3e9ceea731fc17efae8a04c36c037ac763d38a590dddad037e1a6678cf5c.pt"},
    "flocstructure": {"workbook": "flocstructure_train_val_test_split.xlsx", "head": 3,
                      "cache": "dino_3_66489ff4f8ab09d059dd05bdfb95544c3e5eaef5511b20187296029792a41085.pt"},
    "flocsize": {"workbook": "flocsizes_train_val_test_split.xlsx", "head": "mean",
                 "cache": "dino_mean_873aa4692d26bac9145963314adf87bba8076fae95ec3981cecb22d48ad92b6e.pt"},
    "SVI": {"workbook": "SVI_train_val_test_split.xlsx", "head": "mean",
            "cache": "dino_mean_5f0887350a513cf57426acdec6f040a2725f3393f02e6cc54092fc4f3234feff.pt",
            # 13 images were re-saved (same size) after caching; cached embeddings accepted (2026-12-18)
            "allow_changed_mtime": True},
}
SPLIT_NAMES = {"train_eval": "train", "selection": "validation", "test": "test"}


def selection_metric(spec):
    """Macro F1 for classification, MAE for floc size (pp) and SVI."""
    return {"classification": "macro_f1", "proportions": "mae_pp", "regression": "mae"}[spec.kind]


def make_loss(spec, train_frame, device):
    if spec.kind == "classification":
        bags = train_frame.drop_duplicates("experiment_id")
        counts = np.array([(bags.label == name).sum() for name in spec.names], dtype=float)
        if (counts == 0).any():
            raise ValueError("Every categorical output must have training experiments")
        weights = np.power(len(bags) / (len(counts) * counts), 0.5)
        weights /= weights.mean()
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device),
                                        label_smoothing=0.04)
        metadata = {"name": "weighted_cross_entropy", "label_smoothing": 0.04,
                    "class_weight_power": 0.5, "class_weights": dict(zip(spec.names, weights.tolist())),
                    "training_experiment_counts": dict(zip(spec.names, counts.astype(int).tolist()))}
    elif spec.kind == "proportions":
        criterion = nn.MSELoss()
        metadata = {"name": "MSE", "units": "fractions_squared"}

    elif spec.kind == "regression":
        criterion = nn.MSELoss()
        metadata = {"name": "MSE", "target": spec.names[0]}

    else:
        raise ValueError(f"Unknown target kind: {spec.kind}")
    return criterion, metadata


def run_epoch(model, loader, spec, criterion, device, optimizer=None, clip=1.0):
    model.train(optimizer is not None)
    all_logits, all_targets, ids, counts = [], [], [], []
    for features, mask, targets, names, sizes in loader:
        features, mask = features.to(device), mask.to(device)
        targets = targets.to(device, dtype=torch.long if spec.kind == "classification" else torch.float32)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(features, mask)
            if spec.kind == "classification":
                values = logits
            elif spec.kind == "proportions":
                values = logits.softmax(-1)
            elif spec.kind == "regression":
                values = logits.squeeze(-1)
            else:
                raise ValueError(f"Unknown target kind: {spec.kind}")

            loss = criterion(values, targets)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training/evaluation loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
                optimizer.step()
        all_logits.append(logits.detach().cpu())
        all_targets.append(targets.detach().cpu())
        ids.extend(names)
        counts.extend(sizes)
    logits, targets = torch.cat(all_logits), torch.cat(all_targets)
    if spec.kind == "classification":
        prediction = logits.softmax(-1).numpy()

    elif spec.kind == "proportions":
        prediction = logits.softmax(-1).numpy()

    elif spec.kind == "regression":
        prediction = logits.squeeze(-1).numpy()

    else:
        raise ValueError(f"Unknown target kind: {spec.kind}")

    truth = targets.numpy()
    metrics = score_predictions(spec, truth, prediction)
    # Compute the exact global weighted loss; a batch-size weighted average of
    # class-weighted CE batch means would depend on the batching arrangement.
    with torch.no_grad():
        if spec.kind == "classification":
            values = logits
        elif spec.kind == "proportions":
            values = logits.softmax(-1)
        elif spec.kind == "regression":
            values = logits.squeeze(-1)
        else:
            raise ValueError(f"Unknown target kind: {spec.kind}")
        metrics["loss"] = float(criterion(values.to(device), targets.to(device)))
    return metrics, prediction_frame(spec, ids, counts, truth, prediction)


def fit(model, loaders, spec, criterion, device, output, metadata, recipe=Recipe()):
    output = Path(output)
    if recipe.epochs < 1 or recipe.patience < 1:
        raise ValueError("Epochs and patience must be positive")
    metric = selection_metric(spec)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=recipe.epochs, eta_min=recipe.learning_rate * recipe.minimum_lr_factor)
    best_score, best_loss, best_epoch, stale, history = -float("inf"), float("inf"), 0, 0, []
    for epoch in range(1, recipe.epochs + 1):
        train_metrics, _ = run_epoch(model, loaders["train"], spec, criterion, device, optimizer, recipe.gradient_clip)
        val_metrics, _ = run_epoch(model, loaders["selection"], spec, criterion, device)
        value = val_metrics[metric]
        score = value if spec.kind == "classification" else -value
        improved = score > best_score + 1e-12
        tied_better_loss = abs(score - best_score) <= 1e-12 and val_metrics["loss"] < best_loss
        stale = 0 if improved else stale + 1
        if improved or tied_better_loss:
            best_score, best_loss, best_epoch = score, val_metrics["loss"], epoch
            atomic_save({"model_state": model.state_dict(), "epoch": epoch, "metrics": val_metrics,
                         "task": spec.metadata(), "design": FIXED_DESIGN, "design_hash": design_hash(),
                         "recipe": asdict(recipe), "selection_metric": metric, "run": metadata}, output / "best.pt")
        history.append({"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                        **{f"train_{k}": v for k, v in train_metrics.items() if isinstance(v, (int, float))},
                        **{f"val_{k}": v for k, v in val_metrics.items() if isinstance(v, (int, float))}})
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        write_json(output / "latest_epoch_metrics.json", {"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        print(f"Epoch {epoch}/{recipe.epochs} | train loss {train_metrics['loss']:.6f} | val loss {val_metrics['loss']:.6f} | "
              f"val {metric} {value:.6f}{' *' if improved or tied_better_loss else ''} | stale {stale}/{recipe.patience}",
              flush=True)
        scheduler.step()
        if stale >= recipe.patience:
            break
    saved = torch.load(output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state"], strict=True)
    # Evaluate the selected weights once per split (no augmentation). Test is
    # never evaluated during training or selection.
    summary_rows, all_predictions = [], []
    for role in ("train_eval", "selection", "test"):
        if role not in loaders:
            continue
        split = SPLIT_NAMES[role]
        metrics, predictions = run_epoch(model, loaders[role], spec, criterion, device)
        write_json(output / f"{split}_metrics.json", {"selected_epoch": best_epoch, **metrics})
        predictions.to_csv(output / f"{split}_predictions.csv", index=False)
        if len(predictions):
            row = summary_metrics(spec, predictions)
            summary_rows.append({"variant": f"dino_head{metadata.get('head', '')}", "split": split, **row})
            all_predictions.append(predictions.assign(split=split))
            report_split(spec, predictions, split, output)
            print(f"---- {split}: " + " | ".join(f"{k} {v:.4f}" for k, v in row.items() if k != "n") + f" (n={row['n']})",
                  flush=True)
    if summary_rows:
        pd.DataFrame(summary_rows).set_index(["variant", "split"]).to_csv(output / "summary_metrics.csv")
        pd.concat(all_predictions).to_csv(output / "predictions.csv", index=False)
    summary = {"selected_epoch": best_epoch, "epochs_run": len(history), "selection_metric": metric,
               "selection_value": best_score if spec.kind == "classification" else -best_score,
               "has_untouched_test": "test" in loaders, "status": "complete"}
    write_json(output / "run_summary.json", summary)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(TASKS), help="Use the pinned workbook, head and cache of a task")
    parser.add_argument("--dataset", "--workbook", type=Path, help="XLSX with train, validation and test sheets")
    parser.add_argument("--head", help="DINO head 0..5 or mean (overrides the task's head)")
    parser.add_argument("--cache-file", type=Path, help="Cache .pt holding that head (default: the task's pinned "
                        "file, or the single complete cache found in --cache-dir)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--allow-changed-mtime", action="store_true",
                        help="Accept cached embeddings of images whose mtime (not size) changed after caching")
    parser.add_argument("--out", type=Path, help="New output directory (default: outputs/model_results/DINO/<task>)")
    parser.add_argument("--device", default="cuda:0", help="Torch device; respects CUDA_VISIBLE_DEVICES")
    parser.add_argument("--inspect", action="store_true", help="Validate inputs and cache lookup; no training")
    args = parser.parse_args(argv)
    task = TASKS.get(args.task, {})
    if args.task:
        args.dataset = args.dataset or SPLIT_DIR / task["workbook"]
        args.out = args.out or RESULTS_ROOT / args.task
        args.allow_changed_mtime = args.allow_changed_mtime or task.get("allow_changed_mtime", False)
        if args.head is None:
            args.head = task["head"]
            args.cache_file = args.cache_file or args.cache_dir / task["cache"]
    if args.dataset is None:
        parser.error("give --task or --dataset")
    if args.head is None:
        parser.error("give --head (or --task)")
    try:
        args.head = parse_head(args.head)
    except ValueError as error:
        parser.error(str(error))
    if not args.inspect and args.out is None:
        parser.error("--out is required for training")
    return args


def main(argv=None):
    args = parse_args(argv)
    spec, frame, selection, policy = load_workbook(args.dataset)
    if selection != "validation" or "test" not in set(frame.split):
        raise ValueError("This trainer needs train, validation and test sheets: epochs are selected on "
                         "validation and test is only evaluated once with the selected weights")
    if args.cache_file is None:
        found = find_complete_caches(frame, args.head, args.cache_dir)
        if len(found) != 1:
            raise ValueError(f"Need exactly one cache with head {args.head} containing every image, found "
                             f"{[p.name for p in found]}; pass --cache-file")
        args.cache_file = found[0]
    features, cache = load_cached_features(frame, args.head, args.cache_file, args.allow_changed_mtime)
    counts = {name: {"images": len(rows), "experiments": rows.experiment_id.nunique()}
              for name, rows in frame.groupby("split", sort=False)}
    description = {"task": spec.metadata(), "selection_sheet": selection, "evaluation_policy": policy,
                   "selection_metric": selection_metric(spec), "head": args.head, "cache": cache,
                   "splits": counts, "design": FIXED_DESIGN, "design_hash": design_hash()}
    print(json.dumps({k: v for k, v in description.items() if k != "design"}, indent=2, default=str), flush=True)
    if args.inspect:
        return
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; specify --device cpu for CPU execution")
        torch.cuda.set_device(device)
    recipe = Recipe()
    seed_all(recipe.seed)
    torch.set_num_threads(4)
    output = args.out.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    metadata = {**description, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "dataset": str(args.dataset.resolve()), "dataset_sha256": file_hash(args.dataset),
                "recipe": asdict(recipe)}
    write_json(output / "config.json", metadata)
    frame.drop(columns=["label_id"], errors="ignore").to_csv(output / "image_assignments.csv", index=False)
    seed_all(recipe.seed)
    train = frame[frame.split == "train"]
    criterion, loss_metadata = make_loss(spec, train, device)
    metadata["loss"] = loss_metadata
    write_json(output / "config.json", metadata)
    generator = torch.Generator().manual_seed(recipe.seed)
    def loader(rows, training=False, shuffle=False):
        return DataLoader(Bags(rows, features, spec, training=training), batch_size=recipe.batch_size,
                          shuffle=shuffle, generator=generator if shuffle else None, collate_fn=collate_bags)
    loaders = {"train": loader(train, training=True, shuffle=True),
               "selection": loader(frame[frame.split == "validation"]),
               "test": loader(frame[frame.split == "test"]),
               "train_eval": loader(train)}  # no augmentation; final evaluation only
    model = DINOGroupModel(spec.num_outputs).to(device)
    summary = fit(model, loaders, spec, criterion, device, output, metadata, recipe)
    print(f"Completed: {output}\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
