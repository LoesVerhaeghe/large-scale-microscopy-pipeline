#!/usr/bin/env python3
"""Train the shared five-view MIL ViT on a train/validation/test split workbook.

Adapted from the merged MIL ViT pipeline by Nusret (co-author), originally in
data/analysis/mergedModels/MIL/train_mil_svi.py. Model, data views, loss,
optimizer, schedule and accumulation are unchanged. Changes:
  * a validation sheet is required: the epoch (and early stopping) is chosen
    on validation, and test is evaluated once with the selected weights;
  * after selection, the selected model is also evaluated on train with the
    deterministic (non-augmented) views, so train/validation/test are comparable;
  * summary_metrics.csv, per-split predictions, confusion matrices / parity
    plots in the same format as classification_models_with_val/QIA and .../SegFormer;
  * regression tasks (floc size, SVI) select on MAE by default;
  * --task picks the workbook and output folder of one of the five tasks.

Run from the project root, capped at 4 cores, e.g.:
    CUDA_VISIBLE_DEVICES=3 taskset -c 0-3 python classification_models_with_val/ViT_MIL/train_mil.py \\
        --task flocstructure --device cuda:0
"""
import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import PIL
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader

from mil_workbook import load_workbook
from mil_metrics import prediction_frame, report_split, score_predictions, summary_metrics
from mil_utils import PROJECT_ROOT, atomic_save, file_hash, seed_all, write_json
from mil_data import ExperimentBags, collate_bags
from mil_model import DESIGN, MODEL_NAME, MILModel, Recipe, design_hash, load_backbone, resolve_backbone_weights

SPLIT_DIR = PROJECT_ROOT / 'outputs' / 'data_exploration' / 'train_val_test_splits'
RESULTS_ROOT = PROJECT_ROOT / 'outputs' / 'model_results' / 'ViT_MIL'
TASKS = {  # same split workbooks as the QIA and SegFormer models
    'filament_abundance': 'filamentabundance_train_val_test_split_majority.xlsx',
    'filament_effect': 'filamenteffect_train_val_test_split.xlsx',
    'flocstructure': 'flocstructure_train_val_test_split.xlsx',
    'flocsize': 'flocsizes_train_val_test_split.xlsx',
    'flocsize_darkfield': 'flocsizes_darkfield_train_val_test_split.xlsx',  # dark-field images, 200 um
    'SVI': 'SVI_train_val_test_split.xlsx',
}
SPLIT_NAMES = {'train_eval': 'train', 'selection': 'validation', 'test': 'test'}


def selection_metric(spec, recipe=Recipe()):
    if recipe.regression_loss not in ('mse', 'mae') or recipe.regression_selection not in ('rmse', 'mae'):
        raise ValueError('Invalid regression loss or selection metric')
    if spec.kind == 'classification':
        # regression_selection does not apply to classification (always macro F1)
        if recipe.regression_loss != 'mse':
            raise ValueError('Regression loss override requires a target_* proportion workbook')
        return 'macro_f1'
    if spec.kind == 'proportions':
        return 'mae_pp' if recipe.regression_selection == 'mae' else 'rmse_pp'
    if spec.kind == 'regression':
        return 'mae' if recipe.regression_selection == 'mae' else 'rmse'
    raise ValueError(f'Unknown target kind: {spec.kind}')


def make_loss(spec, train, device, regression_loss='mse'):
    if regression_loss not in ('mse', 'mae'):
        raise ValueError('Regression loss must be mse or mae')
    if spec.kind == 'classification':
        if regression_loss != 'mse':
            raise ValueError('Regression loss override requires a target_* proportion workbook')
        bags = train.drop_duplicates('experiment_id')
        counts = np.array([(bags.label == label).sum() for label in spec.names], dtype=float)
        if (counts == 0).any():
            raise ValueError('Every class needs training experiments')
        weights = (len(bags) / (len(counts) * counts)) ** .5
        weights /= weights.mean()
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device),
                                         label_smoothing=.05, reduction='none')
        metadata = {'name': 'weighted_cross_entropy', 'class_weight_power': .5, 'label_smoothing': .05,
                    'class_weights': dict(zip(spec.names, weights.tolist())),
                    'training_experiment_counts': dict(zip(spec.names, counts.astype(int).tolist())),
                    'accumulation_normalization': 'sum weighted losses / sum target-class weights across the effective batch'}
    elif spec.kind == 'proportions':
        criterion = nn.L1Loss(reduction='sum') if regression_loss == 'mae' else nn.MSELoss(reduction='sum')
        metadata = {'name': 'MAE' if regression_loss == 'mae' else 'MSE',
                    'units': 'fractions' if regression_loss == 'mae' else 'fractions_squared',
                    'accumulation_normalization': ('sum absolute errors' if regression_loss == 'mae' else 'sum squared errors')
                                                  + ' / all effective-batch target components'}
    elif spec.kind == 'regression':
        criterion = nn.L1Loss(reduction='sum') if regression_loss == 'mae' else nn.MSELoss(reduction='sum')
        metadata = {'name': 'MAE' if regression_loss == 'mae' else 'MSE',
                     'target': spec.names[0], 'accumulation_normalization': ('sum absolute errors' if regression_loss == 'mae'
                else 'sum squared errors' ) + ' / all effective-batch targets' }
    else:
        raise ValueError(f'Unknown target kind: {spec.kind}')
    return criterion, metadata


def loss_terms(spec, criterion, logits, targets):
    if spec.kind == 'classification':
        numerator = criterion(logits.float(), targets).sum()
        denominator = criterion.weight[targets].sum() if criterion.weight is not None else targets.numel()
    elif spec.kind == 'proportions':
        numerator = criterion(logits.float().softmax(-1), targets.float())
        denominator = targets.numel()
    elif spec.kind == 'regression':
        values = logits.float().squeeze(-1)
        numerator = criterion(values, targets.float())
        denominator = targets.numel()    
    denominator = float(denominator)
    if not torch.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0:
        raise ValueError('Nonfinite loss or invalid normalization')
    return numerator, denominator


def optimizer_groups(model, recipe):
    trainable_backbone = {id(p) for block in model.backbone.blocks[-2:] for p in block.parameters()}
    trainable_backbone.update(id(p) for p in model.backbone.norm.parameters())
    if hasattr(model.backbone, 'fc_norm'):
        trainable_backbone.update(id(p) for p in model.backbone.fc_norm.parameters())
    buckets = {}
    for name, parameter in model.named_parameters():
        role = 'backbone' if name.startswith('backbone.') else 'head'
        if role == 'backbone' and id(parameter) not in trainable_backbone:
            continue
        no_decay = parameter.ndim <= 1 or any(token in name for token in ('pos_embed', 'cls_token', 'reg_token'))
        decay = 0. if no_decay else recipe.weight_decay
        buckets.setdefault((role, decay), []).append(parameter)
    return [{'params': values, 'role': role, 'weight_decay': decay,
             'lr': recipe.backbone_lr if role == 'backbone' else recipe.head_lr}
            for (role, decay), values in buckets.items()]


def set_rates(optimizer, recipe, update, updates_per_epoch):
    total = recipe.epochs * updates_per_epoch
    def cosine(step, duration):
        progress = min(1., max(0., step / max(1, duration - 1)))
        return recipe.minimum_lr_factor + (1 - recipe.minimum_lr_factor) * .5 * (1 + math.cos(math.pi * progress))
    head = recipe.head_lr * cosine(update, total)
    thaw = recipe.freeze_epochs * updates_per_epoch
    step = update - thaw
    backbone = 0.
    if step >= 0:
        warmup = max(1., recipe.unfreeze_warmup_epochs * updates_per_epoch)
        backbone = recipe.backbone_lr * min(1., (step + 1) / warmup) * cosine(step, total - thaw)
    for group in optimizer.param_groups:
        group['lr'] = backbone if group['role'] == 'backbone' else head


def run_epoch(model, loader, spec, criterion, device, optimizer=None, recipe=Recipe(), epoch=1):
    training = optimizer is not None
    if training:
        model.configure_finetuning(epoch <= recipe.freeze_epochs)
        loader.dataset.set_epoch(epoch)
    model.train(training)
    if not len(loader):
        raise ValueError('Empty experiment loader')
    logits_rows, targets_rows, ids, counts = [], [], [], []
    total_numerator = total_denominator = window_denominator = 0.
    updates_per_epoch = math.ceil(len(loader) / recipe.accumulation_steps)
    window = updates = 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    for index, (views, bag_index, targets, names, paths) in enumerate(loader):
        views, bag_index = views.to(device, non_blocking=True), bag_index.to(device)
        targets = targets.to(device, dtype=torch.long if spec.kind == 'classification' else torch.float32)
        with torch.set_grad_enabled(training):
            logits = model(views, bag_index, len(targets))
            numerator, denominator = loss_terms(spec, criterion, logits, targets)
            if training:
                # Backpropagate sums first. Normalizing each one-bag loss would
                # cancel class weights and incorrectly scale incomplete windows.
                numerator.backward()
                window += 1
                window_denominator += denominator
                if window == recipe.accumulation_steps or index == len(loader) - 1:
                    set_rates(optimizer, recipe, (epoch - 1) * updates_per_epoch + updates, updates_per_epoch)
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(window_denominator)
                    nn.utils.clip_grad_norm_(model.parameters(), recipe.gradient_clip, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    window = 0; window_denominator = 0.; updates += 1
        total_numerator += float(numerator.detach())
        total_denominator += denominator
        logits_rows.append(logits.detach().float().cpu())
        targets_rows.append(targets.detach().cpu())
        ids.extend(names); counts.extend(len(p) for p in paths)
        del views, bag_index, targets, logits, numerator
    logits = torch.cat(logits_rows)
    truth = torch.cat(targets_rows).numpy()
    if spec.kind == 'classification':
        prediction = logits.softmax(-1).numpy()
    elif spec.kind == 'proportions':
        prediction = logits.softmax(-1).numpy()
    elif spec.kind == 'regression':
        prediction = logits.squeeze(-1).numpy()
    metrics = score_predictions(spec, truth, prediction)
    metrics['loss'] = total_numerator / total_denominator
    if training:
        metrics['optimizer_updates'] = updates
    return metrics, prediction_frame(spec, ids, counts, truth, prediction)


def make_loaders(subsets, spec, recipe, workers):
    generator = torch.Generator().manual_seed(recipe.seed)
    loaders = {}
    for role, frame in subsets.items():
        training = role == 'train'
        dataset = ExperimentBags(frame, spec, training=training, seed=recipe.seed)
        kwargs = {'prefetch_factor': 1} if workers else {}
        loaders[role] = DataLoader(dataset, batch_size=1, shuffle=training, num_workers=workers,
                                   generator=generator if training else None, collate_fn=collate_bags,
                                   pin_memory=torch.cuda.is_available(), persistent_workers=False, **kwargs)
    return loaders


def fit(model, loaders, spec, criterion, device, output, metadata, recipe=Recipe(), save_checkpoint=True, summary_name='run_summary.json'):
    output = Path(output)
    metric = selection_metric(spec, recipe)
    optimizer = torch.optim.AdamW(optimizer_groups(model, recipe))
    best_score = -float('inf'); best_loss = float('inf'); selected_epoch = stale = 0
    selected_state, history = None, []
    started = time.monotonic()
    for epoch in range(1, recipe.epochs + 1):
        training, _ = run_epoch(model, loaders['train'], spec, criterion, device, optimizer, recipe, epoch)
        selection, _ = run_epoch(model, loaders['selection'], spec, criterion, device)
        value = selection[metric]
        score = value if spec.kind == 'classification' else -value
        improved = score > best_score + 1e-12
        tied = abs(score - best_score) <= 1e-12 and selection['loss'] < best_loss
        stale = 0 if improved else stale + 1
        if improved or tied:
            best_score, best_loss, selected_epoch = score, selection['loss'], epoch
            selected_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if save_checkpoint:
                atomic_save({'model_state': selected_state, 'epoch': epoch, 'metrics': selection,
                             'task': spec.metadata(), 'design': DESIGN, 'design_hash': design_hash(),
                             'recipe': asdict(recipe), 'selection_metric': metric,
                             'run': metadata}, output / 'best.pt')
        record = {'epoch': epoch, 'backbone_frozen': epoch <= recipe.freeze_epochs,
                  'head_lr': max(g['lr'] for g in optimizer.param_groups if g['role'] == 'head'),
                  'backbone_lr': max(g['lr'] for g in optimizer.param_groups if g['role'] == 'backbone'),
                  **{f'train_{k}': v for k, v in training.items() if isinstance(v, (int, float))},
                  **{f'val_{k}': v for k, v in selection.items() if isinstance(v, (int, float))}}
        history.append(record)
        pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
        write_json(output / 'latest_epoch_metrics.json', {'epoch': epoch, 'train': training, 'validation': selection})
        print(f'Epoch {epoch}/{recipe.epochs} | train loss {training["loss"]:.4f} | val loss {selection["loss"]:.4f} | '
              f'val {metric} {value:.6f}{" *" if improved or tied else ""} | '
              f'backbone frozen {record["backbone_frozen"]} | stale {stale}/{recipe.patience}', flush=True)
        if stale >= recipe.patience:
            break
    if selected_state is None:
        raise ValueError('No model selected')
    model.load_state_dict(selected_state, strict=True)
    del selected_state
    # Evaluate the selected weights once per split, all with deterministic views.
    summary_rows, all_predictions = [], []
    for role in ('train_eval', 'selection', 'test'):
        if role not in loaders:
            continue
        split = SPLIT_NAMES[role]
        metrics, predictions = run_epoch(model, loaders[role], spec, criterion, device)
        write_json(output / f'{split}_metrics.json', {'selected_epoch': selected_epoch, **metrics})
        predictions.to_csv(output / f'{split}_predictions.csv', index=False)
        if len(predictions):
            row = summary_metrics(spec, predictions)
            summary_rows.append({'variant': 'vit_mil', 'split': split, **row})
            all_predictions.append(predictions.assign(split=split))
            report_split(spec, predictions, split, output)
            print(f'---- {split}: ' + ' | '.join(f'{k} {v:.4f}' for k, v in row.items() if k != 'n') + f' (n={row["n"]})',
                  flush=True)
    if summary_rows:
        pd.DataFrame(summary_rows).set_index(['variant', 'split']).to_csv(output / 'summary_metrics.csv')
        pd.concat(all_predictions).to_csv(output / 'predictions.csv', index=False)
    summary = {'status': 'complete', 'selected_epoch': selected_epoch, 'epochs_run': len(history),
               'selection_metric': metric,
               'selection_value': best_score if spec.kind == 'classification' else -best_score,
               'has_untouched_test': 'test' in loaders, 'runtime_seconds': time.monotonic() - started,
               'peak_cuda_memory_mb': torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == 'cuda' else None}
    write_json(output / summary_name, summary)
    return summary


def build_metadata(args, spec, frame, recipe):
    weights = resolve_backbone_weights(args.backbone_checkpoint)
    here = Path(__file__).resolve().parent
    files = [here / name for name in ('train_mil.py', 'mil_model.py', 'mil_data.py', 'mil_workbook.py',
                                      'mil_metrics.py', 'mil_utils.py')]
    metadata = {'model': 'merged_MIL_ViT', 'task': spec.metadata(), 'dataset': str(args.dataset.resolve()),
                'dataset_sha256': file_hash(args.dataset), 'design': DESIGN, 'design_hash': design_hash(),
                'selection_metric': selection_metric(spec, recipe),
                'recipe': asdict(recipe), 'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'source_sha256': {str(p.relative_to(PROJECT_ROOT)): file_hash(p) for p in files},
                'backbone': {'model': MODEL_NAME, 'weights': str(weights), 'sha256': file_hash(weights),
                             'pretraining': 'ImageNet21k_then_ImageNet1k' if args.backbone_checkpoint is None else 'user-supplied initialization; provenance must match official ImageNet weights',
                             'expected_pretraining_normalization': timm.get_pretrained_cfg(MODEL_NAME).mean,
                             'applied_normalization': [.485, .456, .406]},
                'versions': {'torch': str(torch.__version__), 'timm': timm.__version__, 'pillow': PIL.__version__},
                'splits': {name: {'experiments': int(rows.experiment_id.nunique()), 'images': len(rows)}
                           for name, rows in frame.groupby('split', sort=False)},
                'image_identity': [[str(row.resolved_image_path), Path(row.resolved_image_path).stat().st_size,
                                    Path(row.resolved_image_path).stat().st_mtime_ns] for row in frame.itertuples()],
                'cache_policy': 'no feature cache; backbone weights change during training',
                'training_metrics_policy': 'online augmented training predictions; selection/test use deterministic views'}
    return metadata, weights


def parser_arguments(parser):
    parser.add_argument('--task', choices=sorted(TASKS),
                        help=f'Use the task workbook in {SPLIT_DIR} and write to {RESULTS_ROOT}/<task>')
    parser.add_argument('--dataset', '--workbook', type=Path, help='Workbook with train/validation/test sheets')
    parser.add_argument('--out', type=Path, help='New output folder (must not exist)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--backbone-checkpoint', type=Path, help='Local official ImageNet initialization weights; not a resume checkpoint')
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--view-batch-size', type=int, default=4, help='Memory microbatch; never drops images/views')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--patience', type=int, default=25)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--regression-loss', choices=('mse', 'mae'), default='mse',
                        help='Loss for proportion or continuous regression targets; classification keeps weighted CE')
    parser.add_argument('--regression-selection', choices=('rmse', 'mae'), default='mae',
                        help='Checkpoint selection and patience metric for non-classification targets')
    parser.add_argument('--inspect', action='store_true', help='Validate dataset and describe task; no model loading/training')


def recipe_from_args(args):
    if min(args.epochs, args.patience, args.view_batch_size) < 1 or args.num_workers < 0 or args.seed < 0:
        raise ValueError('Epochs, patience and microbatch must be positive; workers/seed nonnegative')
    return replace(Recipe(), epochs=args.epochs, patience=args.patience, view_batch_size=args.view_batch_size,
                   seed=args.seed, regression_loss=args.regression_loss,
                   regression_selection=args.regression_selection)


def setup_device(name):
    device = torch.device(name)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; use --device cpu for a CPU fixture')
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(4)
    return device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser_arguments(parser)
    args = parser.parse_args()
    if args.task:
        args.dataset = args.dataset or SPLIT_DIR / TASKS[args.task]
        args.out = args.out or RESULTS_ROOT / args.task
    if args.dataset is None:
        parser.error('give --task or --dataset')
    recipe = recipe_from_args(args)
    if not args.inspect and args.out is None:
        parser.error('--out is required for training')
    spec, frame, selection, policy = load_workbook(args.dataset)
    if selection != 'validation' or 'test' not in set(frame.split):
        raise ValueError('This trainer needs train, validation and test sheets: epochs are selected on '
                         'validation and test is only evaluated once with the selected weights')
    description = {'task': spec.metadata(), 'selection_sheet': selection, 'evaluation_policy': policy,
                   'selection_metric': selection_metric(spec, recipe), 'design': DESIGN, 'recipe': asdict(recipe),
                   'splits': {role: {'experiments': int(rows.experiment_id.nunique()), 'images': len(rows)}
                              for role, rows in frame.groupby('split', sort=False)}}
    print(json.dumps(description, indent=2), flush=True)
    if args.inspect:
        return
    device = setup_device(args.device)
    metadata, weights = build_metadata(args, spec, frame, recipe)
    metadata.update(selection_sheet=selection, evaluation_policy=policy,
                    resolved_precision='backbone_bfloat16' if device.type == 'cuda' and torch.cuda.is_bf16_supported() else 'float32')
    output = args.out.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'config.json', metadata)
    frame.to_csv(output / 'image_assignments.csv', index=False)
    seed_all(recipe.seed)
    model = MILModel(spec.num_outputs, load_backbone(weights), recipe.view_batch_size).to(device)
    seed_all(recipe.seed)
    criterion, loss_metadata = make_loss(spec, frame[frame.split == 'train'], device, recipe.regression_loss)
    metadata['loss'] = loss_metadata
    write_json(output / 'config.json', metadata)
    subsets = {'train': frame[frame.split == 'train'], 'selection': frame[frame.split == 'validation'],
               'test': frame[frame.split == 'test'],
               'train_eval': frame[frame.split == 'train']}  # deterministic views, final evaluation only
    summary = fit(model, make_loaders(subsets, spec, recipe, args.num_workers), spec, criterion,
                  device, output, metadata, recipe)
    print(f'Completed {output}\n' + json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
