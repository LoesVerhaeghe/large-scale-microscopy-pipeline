# DINO bag models (train / validation / test)

Experiment-level models on **frozen DINO embeddings**: every image is represented by
a pre-computed DINO ViT-S/8 feature vector (CLS token, attention-pooled patch tokens
and the attention map of one chosen head); a small bag network pools the images of an
experiment (masked mean + std) and predicts the target.

**Credits.** The DINO pretraining, feature extraction, bag network and training recipe
were designed and written by **Nusret** (co-author), originally in
`data/analysis/mergedModels/DINO/`. This folder is an adapted copy of the *classification
part only*; every file states its source and what changed.

## Embeddings

The embeddings are **not** extracted or stored here. They are read in place from the
existing cache `data/analysis/mergedModels/DINO/feature_cache/` (made by Nusret's
`train_dino.py`, checkpoint `DinoV1/output/microscopyDINOPhaseContrast_Pretrained/checkpoint0500.pth`).
`dino_features.py` looks every image up **by path** (the original cache key depends on the
row order of a workbook, which changes with the new split) and checks the head, the feature
dimension, that every image is present and that its file size is unchanged.

## Tasks and heads

The head is chosen by hand per task (from the attention maps) and pinned in `TASKS`
in `train_dino.py`, together with the cache file that holds it:

| `--task` | Head | Model selection (validation) |
|---|---|---|
| `filament_abundance` | 1 | macro F1 |
| `filament_effect` | 5 | macro F1 |
| `flocstructure` | 3 | macro F1 |
| `flocsize` | mean | MAE (pp) |
| `SVI` | mean | MAE (mL/g) |

SVI: 13 images were re-saved (same size, newer modification time) after their embeddings
were cached; the cached embeddings were accepted (`allow_changed_mtime`), and the list is
recorded in each run's `config.json`.

All pinned caches were extracted with torch 2.3 / Pillow 11.1.

## Protocol

Same as `../QIA`, `../SegFormer` and `../ViT_MIL`: train on `train` (up to 150 epochs,
patience 25), choose the epoch on `validation`, then evaluate the selected weights once
on train, validation and test (no augmentation). The test set is not used for any choice.

## Usage

From the project root (CPU capped at 4 cores):

```bash
# check workbook + cache lookup, no training
python classification_models_with_val/DINO/train_dino.py --task SVI --inspect

# train one task (a few minutes; the embeddings are pre-computed)
CUDA_VISIBLE_DEVICES=3 taskset -c 0-3 python classification_models_with_val/DINO/train_dino.py --task flocsize

# another head: --head 0..5|mean (the cache file is found if exactly one complete cache exists)
python classification_models_with_val/DINO/train_dino.py --task flocsize --head 5 --out outputs/model_results/DINO/flocsize_head5

# tests (CPU, fake caches, no DINO weights needed)
taskset -c 0-3 python classification_models_with_val/DINO/test_dino.py
```

Workbook loading, metrics and utilities are shared with `../ViT_MIL`
(`mil_workbook.py`, `mil_metrics.py`, `mil_utils.py`).

## Outputs

`outputs/model_results/DINO/<task>/` (must not exist yet): `summary_metrics.csv`
(train / validation / test, same metrics and names as the other models), `predictions.csv`,
`{split}_metrics.json`, `{split}_predictions.csv`, confusion matrices or parity plots,
`history.csv`, `best.pt`, `config.json` (head, cache file, checkpoint hash, accepted
mtime changes), `run_summary.json`.
