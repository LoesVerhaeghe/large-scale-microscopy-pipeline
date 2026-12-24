#!/usr/bin/env python3
"""
Visualise the per-image DINO embeddings of the DINO filament-abundance model as vector boxes.

Per image the cached frozen-DINO feature vector (4866 values: 770 semantic = CLS token 384 +
attention-pooled patch tokens 384 + attention entropy + attention peak, and the 64 x 64
attention map of head 1) goes through the trained bag network (best.pt, dino_model.py):
    semantic (128) = semantic_projection(770 semantic values)   LayerNorm -> Linear -> GELU
    spatial  (128) = map_encoder(64 x 64 attention map)        small CNN -> Linear -> GELU
Both are drawn as vertical rounded boxes showing dimensions 1, 2, ..., 128:
spatial in dark blue, semantic in a lighter blue.

and the next steps, also drawn as boxes:
    image (128)      = LayerNorm(semantic + tanh(spatial_residual_scale) * spatial)
    inspection (256) = [mean, std] of the image embeddings -> output head
Sanity check: the recomputed prediction is printed next to the stored predictions.csv.

Outputs (default: outputs/approach_visualisation/dino_embeddings/)
    boxes/<image>_spatial.png      spatial embedding (dark blue)
    boxes/<image>_semantic.png     semantic embedding (lighter blue)
    boxes/<image>_image.png        image-level embedding (light green)
    boxes/experiment.png           inspection-level embedding [mean, std] (light orange)
    embeddings.csv                            all values

Run from the project root (CPU, 4 cores):
    taskset -c 0-3 python classification_models_with_val/DINO/visualize_dino_embeddings.py
"""
import argparse
import json
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "4"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dino_model import FEATURE_DIM, MAP_SIDE, SEMANTIC_DIM, DINOGroupModel, masked_mean_std  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIS_DIR = PROJECT_ROOT / "outputs" / "approach_visualisation"
RUN_DIR = PROJECT_ROOT / "outputs" / "model_results" / "DINO" / "filament_abundance"
ASSIGNMENTS = PROJECT_ROOT / "outputs" / "model_results" / "ViT_MIL" / "filament_abundance" / "image_assignments.csv"

SPATIAL_STYLE = dict(fill="#1F3864", edge="#0B1730", text_color="white")    # dark blue
SEMANTIC_STYLE = dict(fill="#2E75B6", edge="#1F4E79", text_color="white")   # lighter blue
IMAGE_STYLE = dict(fill="#A9D18E", edge="#548235", text_color="#1E3A12")      # light green: image level
EXPERIMENT_STYLE = dict(fill="#F4B183", edge="#C55A11", text_color="#4A2006")  # light orange: inspection level
LABEL_FONTSIZE = 15


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", default="M192232")
    p.add_argument("--run-dir", type=Path, default=RUN_DIR)
    p.add_argument("--out-dir", type=Path, default=VIS_DIR / "dino_embeddings")
    p.add_argument("--decimals", type=int, default=2)
    return p.parse_args()


def fmt(v, decimals):
    return f"{v:.{decimals}f}".replace("-", "\u2212")


def draw_box(ax, x, y, values, label=None, decimals=2, show=(0, 1, -1), fill="#156082", edge="#042433",
             text_color="white"):
    entries = [fmt(values[i], decimals) for i in show[:-1]] + ["\u22ee", fmt(values[show[-1]], decimals)]
    W, step = 1.0, 0.55
    H = len(entries) * step + 0.25
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.12", fc=fill, ec=edge, lw=2))
    for k, txt in enumerate(entries):
        dots = txt == "\u22ee"
        ax.text(x + W / 2, y + H - 0.12 - step * (k + 0.5), txt, ha="center", va="center", color=text_color,
                fontsize=15 if dots else 12, fontweight="bold" if dots else "normal")
    if label:
        ax.text(x + W / 2, y - 0.08, label, ha="center", va="top", fontsize=LABEL_FONTSIZE)
    return W, H


def save_single_box(values, path, decimals, style):
    fig, ax = plt.subplots(figsize=(1.1, 2.2))
    W, H = draw_box(ax, 0, 0, values, decimals=decimals, **style)
    ax.set_xlim(-0.05, W + 0.05); ax.set_ylim(-0.05, H + 0.05)
    ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(path, dpi=300, bbox_inches="tight", transparent=True, pad_inches=0.02)
    plt.close(fig)


def load_cached_rows(cache_file, paths):
    meta = json.loads(Path(cache_file).with_suffix(".json").read_text())
    index = {row[0]: i for i, row in enumerate(meta["rows"])}
    idx = [index[str(Path(p).resolve())] for p in paths]
    saved = torch.load(cache_file, map_location="cpu", weights_only=True, mmap=True)
    feats = saved["features"][torch.as_tensor(idx)].clone()
    if feats.shape[1] != FEATURE_DIM:
        raise ValueError(f"Unexpected feature dimension {feats.shape[1]}")
    return feats


def main():
    args = parse_args()
    torch.set_num_threads(4)
    config = json.loads((args.run_dir / "config.json").read_text())
    names_cls = config["task"]["names"]

    a = pd.read_csv(ASSIGNMENTS)
    a = a[a.experiment_id == args.experiment].sort_values("image_index_within_experiment")
    paths = [Path(p) for p in a.resolved_image_path]
    stems = [p.stem for p in paths]
    feats = load_cached_rows(config["cache"]["cache_file"], paths)          # (n_img, 4866)

    model = DINOGroupModel(len(names_cls))
    model.load_state_dict(torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=True)["model_state"])
    model.eval()

    with torch.no_grad():
        semantic = model.semantic_projection(feats[:, :SEMANTIC_DIM])
        maps = feats[:, SEMANTIC_DIM:].reshape(len(feats), 1, MAP_SIDE, MAP_SIDE)
        spatial = model.map_encoder(maps * MAP_SIDE ** 2)                 # same scaling as forward()
        scale = model.spatial_residual_scale.tanh()
        image = model.image_fusion(semantic + scale * spatial)
        mask = torch.ones(1, len(feats), dtype=torch.bool)
        inspection = masked_mean_std(image[None], mask)[0]
        logits = model.output(inspection[None])
        check = model(feats[None], mask)
    if not torch.allclose(logits, check, atol=1e-5):
        raise RuntimeError("Step-by-step computation does not reproduce the model output")
    probs = logits.softmax(-1)[0].numpy()

    out = args.out_dir
    (out / "boxes").mkdir(parents=True, exist_ok=True)
    rows = []
    for n, sp, se, im in zip(stems, spatial.numpy(), semantic.numpy(), image.numpy()):
        save_single_box(sp, out / "boxes" / f"{n}_spatial.png", args.decimals, SPATIAL_STYLE)
        save_single_box(se, out / "boxes" / f"{n}_semantic.png", args.decimals, SEMANTIC_STYLE)
        save_single_box(im, out / "boxes" / f"{n}_image.png", args.decimals, IMAGE_STYLE)
        for kind, v in (("spatial", sp), ("semantic", se), ("image", im)):
            rows.append({"image": n, "embedding": kind, **dict(enumerate(v))})
        print(f"{n}: spatial {sp.shape} range {sp.min():.2f}..{sp.max():.2f} | "
              f"semantic {se.shape} range {se.min():.2f}..{se.max():.2f}")
    rows.append({"image": args.experiment, "embedding": "inspection [mean, std]", **dict(enumerate(inspection.numpy()))})
    save_single_box(inspection.numpy(), out / "boxes" / "experiment.png", args.decimals, EXPERIMENT_STYLE)
    pd.DataFrame(rows).to_csv(out / "embeddings.csv", index=False)

    print(f"tanh(spatial_residual_scale) = {scale.item():.3f}")
    print("Model prediction (recomputed): " + ", ".join(f"{c} {p:.4f}" for c, p in zip(names_cls, probs)))
    stored = pd.read_csv(args.run_dir / "predictions.csv").set_index("experiment_id")
    if args.experiment in stored.index:
        r = stored.loc[args.experiment]
        print("Stored predictions.csv:        " + ", ".join(f"{c} {r[f'p_{c}']:.4f}" for c in names_cls))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
