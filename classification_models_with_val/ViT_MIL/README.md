# ViT MIL models (train / validation / test)

Five-view multiple-instance-learning (MIL) ViT that predicts experiment-level
sludge properties from all microscopy images of an experiment.

**Credits.** The model, data pipeline and training recipe were designed and
written by **Nusret** (co-author), originally in `data/analysis/mergedModels/`.
This folder is an adapted copy; every file states its source and what changed.

## Tasks

| `--task` | Target | Output | Model selection (validation) |
|---|---|---|---|
| `filament_abundance` | Matig / Veel / Zeer veel (majority labels) | 3-class | macro F1 |
| `filament_effect` | Brugvorming / Insnoering / Open vlokstructuur / Overheersing / Weinig of geen | 5-class | macro F1 |
| `flocstructure` | Diffuus / Compact | 2-class | macro F1 |
| `flocsize` | Klein / Middelgroot / Groot / Gedispergeerd (%) | 4 fractions (softmax) | MAE (pp) |
| `flocsize_darkfield` | same as `flocsize`, dark-field images (200 um scale bar) | 4 fractions (softmax) | MAE (pp) |
| `SVI` | SVI (mL/g) | scalar | MAE |

Split workbooks: `outputs/data_exploration/train_val_test_splits/` (made by
`data_exploration/train_val_test_split_newdata_test/`), the same splits as the
QIA and SegFormer models in this folder.

## Protocol

1. Train on `train` (up to 150 epochs, early stopping with patience 25).
2. After every epoch the model is scored on `validation`; the best epoch is kept.
   The test set is not used for any choice.
3. The selected weights are evaluated once on train, validation and test, all with
   deterministic (non-augmented) views.

## Model (unchanged from the original)

`vit_small_patch16_384.augreg_in21k_ft_in1k` (ImageNet-21k -> 1k, via `timm`),
512 px aspect-preserving padded views, a global view plus a 2x2 tile grid per image,
gated tile attention with a global residual, mean + attention bag pooling, and an
MLP head. Two head-only epochs, then the last two transformer blocks are fine-tuned.
Classification uses class-weighted cross-entropy (power 0.5, label smoothing 0.05);
the regression tasks use MSE.

## Usage

From the project root (CPU capped at 4 cores):

```bash
# check a workbook without loading the model
python classification_models_with_val/ViT_MIL/train_mil.py --task flocsize --inspect

# train one task
CUDA_VISIBLE_DEVICES=3 taskset -c 0-3 python classification_models_with_val/ViT_MIL/train_mil.py \
    --task flocstructure --device cuda:0

# all five tasks, one after another
bash classification_models_with_val/ViT_MIL/run_all.sh 3     # GPU id

# tests (CPU, tiny fixtures, no pretrained weights needed)
taskset -c 0-3 python classification_models_with_val/ViT_MIL/test_mil.py
```

The pretrained ViT weights are loaded from the local Hugging Face cache (never
downloaded); `--backbone-checkpoint` can point to the official weights instead.

## Outputs

`outputs/model_results/ViT_MIL/<task>/` (the folder must not exist yet):

- `summary_metrics.csv`: train / validation / test, same metrics and names as QIA and SegFormer
- `predictions.csv` (all splits) and `{train,validation,test}_predictions.csv`
- `{split}_metrics.json`: the extended metrics (per class / per component, bias, JS divergence)
- `confusion_matrix_{split}.png` + `classification_report_{split}.csv`, or `parity_{split}.png`
- `history.csv` (per epoch; `train_*` = online, augmented; `val_*` = validation), `best.pt`
- `config.json` (recipe, design, source and data hashes, image identities), `run_summary.json`
