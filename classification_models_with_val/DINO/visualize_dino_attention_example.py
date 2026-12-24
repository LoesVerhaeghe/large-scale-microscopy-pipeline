#!/usr/bin/env python3
"""
Attention maps of the head used by the DINO filament-abundance model (head 1), for the
images of one example inspection (default: the three M192232 images in
outputs/approach_visualisation/orig_images/).

Model and preprocessing as in visualize_dino_heads.py (and the cached embeddings the DINO
models are trained on): frozen DINO ViT-S/8 teacher, RGB -> 512 x 512 bicubic (aspect ratio
NOT kept) -> ImageNet normalisation -> last block, attention of the CLS token to the
64 x 64 patch tokens of one head, normalised to sum 1. These 4096 values are the spatial
part of the image's DINO feature vector (the other 770 values are semantic features).

Check: the recomputed map is compared with the map in the feature cache that the model was
trained on (config.json of the run -> cache_file; looked up by image path).

Outputs (default: outputs/approach_visualisation/dino_attention/), per image:
    <image>_model_input.png        the 512 x 512 (squashed) image DINO sees
    <image>_head1_map.png          the 64 x 64 attention map itself (square, no axes)
    <image>_head1_overlay.png      attention overlaid on the original image (aspect kept)
    <image>_head1_panel.png        model input | attention map | overlay, with titles
    <image>_head1_map.npy          the raw 64 x 64 map (sums to 1)
and overview_head1.png (one row per image) + colorbar.png.
Colour scale per map: 1st..99th percentile (relative attention, as in visualize_dino_heads.py).

Run from the project root (CPU, 4 cores; a GPU is optional with --device cuda:N):
    taskset -c 0-3 python classification_models_with_val/DINO/visualize_dino_attention_example.py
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
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visualize_dino_heads import (IMAGE_SIZE, MAP_SIDE, N_HEADS, P_HIGH, P_LOW,  # noqa: E402
                                  attention_maps, load_teacher)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIS_DIR = PROJECT_ROOT / "outputs" / "approach_visualisation"
RUN_DIR = PROJECT_ROOT / "outputs" / "model_results" / "DINO" / "filament_abundance"
ASSIGNMENTS = PROJECT_ROOT / "outputs" / "model_results" / "ViT_MIL" / "filament_abundance" / "image_assignments.csv"
CMAP = "inferno"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", default="M192232")
    p.add_argument("--run-dir", type=Path, default=RUN_DIR, help="DINO run (config.json gives head + cache)")
    p.add_argument("--out-dir", type=Path, default=VIS_DIR / "dino_attention")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def scale(m):
    lo, hi = np.percentile(m, (P_LOW, P_HIGH))
    return np.clip((m - lo) / max(hi - lo, 1e-12), 0, 1)


def overlay_rgba(image, attention_map):
    """Same overlay as visualize_dino_heads.overlay, returned as an RGB array."""
    h, w = image.shape[:2]
    up = F.interpolate(torch.from_numpy(attention_map)[None, None], size=(h, w), mode="bilinear",
                       align_corners=False)[0, 0].numpy()
    lo, hi = np.percentile(attention_map, (P_LOW, P_HIGH))
    s = np.clip((up - lo) / max(hi - lo, 1e-12), 0, 1)
    colours = plt.get_cmap(CMAP)(s)
    alpha = 0.85 * s[..., None]
    return ((1 - alpha) * image / 255 + alpha * colours[..., :3])


def cached_maps(cache_file, paths, head):
    """64x64 maps of `paths` from the feature cache (None if not available)."""
    meta = Path(cache_file).with_suffix(".json")
    if not meta.is_file():
        return None
    rows = {row[0]: i for i, row in enumerate(json.loads(meta.read_text())["rows"])}
    idx = [rows.get(str(Path(p).resolve())) for p in paths]
    if None in idx:
        return None
    saved = torch.load(cache_file, map_location="cpu", weights_only=True, mmap=True)
    if saved["signature"].get("head") != head:
        return None
    feats = saved["features"][torch.as_tensor(idx)]
    return feats[:, -MAP_SIDE ** 2:].reshape(len(idx), MAP_SIDE, MAP_SIDE).numpy()


def main():
    args = parse_args()
    torch.set_num_threads(4)
    config = json.loads((args.run_dir / "config.json").read_text())
    head = config["head"]
    head_idx = N_HEADS if head == "mean" else int(head)
    tag = f"head{head}"

    a = pd.read_csv(ASSIGNMENTS)
    a = a[a.experiment_id == args.experiment].sort_values("image_index_within_experiment")
    paths = [Path(p) for p in a.resolved_image_path]
    names = [p.stem for p in paths]

    model = load_teacher(torch.device(args.device))
    maps = []
    for p in paths:
        with Image.open(p) as im:
            maps.append(attention_maps(model, im.convert("RGB"), args.device)[head_idx])
    maps = np.stack(maps)

    cached = cached_maps(config["cache"]["cache_file"], paths, head)
    if cached is None:
        print("Cache check skipped (cache or image rows not found)")
    else:
        for n, m, c in zip(names, maps, cached):
            print(f"{n}: max |recomputed - cached| = {np.abs(m - c).max():.2e} (map max {c.max():.2e})")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap(CMAP)
    panels = []
    for p, n, m in zip(paths, names, maps):
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        model_input = rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
        model_input.save(out / f"{n}_model_input.png")
        np.save(out / f"{n}_{tag}_map.npy", m)
        # 64x64 map as a crisp square image (8 px per patch -> 512 x 512)
        map_rgb = (cmap(scale(m))[..., :3] * 255).astype(np.uint8)
        Image.fromarray(map_rgb).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST).save(
            out / f"{n}_{tag}_map.png")
        ov = (overlay_rgba(np.asarray(rgb, dtype=float), m) * 255).astype(np.uint8)
        Image.fromarray(ov).save(out / f"{n}_{tag}_overlay.png")
        panels.append((n, np.asarray(model_input), m, ov))

        fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw=dict(width_ratios=[1, 1, rgb.width / rgb.height]))
        axes[0].imshow(model_input); axes[0].set_title("DINO input (512 × 512)")
        axes[1].imshow(scale(m), cmap=CMAP, interpolation="nearest"); axes[1].set_title(f"Attention, head {head} (64 × 64)")
        axes[2].imshow(ov); axes[2].set_title("Overlay on original")
        for ax in axes:
            ax.axis("off")
        fig.suptitle(n, fontsize=13)
        fig.tight_layout()
        fig.savefig(out / f"{n}_{tag}_panel.png", dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(len(panels), 3, figsize=(13, 4.2 * len(panels)),
                             gridspec_kw=dict(width_ratios=[1, 1, panels[0][3].shape[1] / panels[0][3].shape[0]]))
    for row, (n, mi, m, ov) in zip(np.atleast_2d(axes), panels):
        row[0].imshow(mi); row[1].imshow(scale(m), cmap=CMAP, interpolation="nearest"); row[2].imshow(ov)
        row[0].set_ylabel(n)
        for ax in row:
            ax.set_xticks([]); ax.set_yticks([])
    for ax, t in zip(np.atleast_2d(axes)[0], ["DINO input (512 × 512)", f"Attention, head {head} (64 × 64)",
                                              "Overlay on original"]):
        ax.set_title(t, fontsize=13)
    fig.tight_layout()
    fig.savefig(out / f"overview_{tag}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(0.4, 3))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=CMAP), cax=ax, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"]); cb.set_label("Relative attention")
    fig.savefig(out / "colorbar.png", dpi=250, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"Head {head}; saved to {out}")


if __name__ == "__main__":
    main()
