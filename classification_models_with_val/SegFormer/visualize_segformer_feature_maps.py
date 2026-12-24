"""
Visualise the feature maps of the frozen SegFormer (MiT-B3) encoder that feed the
SegFormer MIL classifier (crop mode, as in outputs/model_results/<run_name>/SegFormer/).

Per image: the same eval input as the classifier (512x512 centre crop, ImageNet
normalisation) goes through the encoder; the last stage gives a
(512 channels x 16 x 16) feature map, which the classifier global-average-pools
into the 512-d image embedding. This script plots 16 of those 512 channels as a
4x4 grid per image.

Channel choice (--select):
    mean  (default) the 16 channels with the highest mean activation over all
          given images -- the channels that contribute most to the pooled embedding
    var   the 16 channels whose activation varies most spatially (most structure)
    first channels 0..15
The same 16 channels and the same colour scale per channel are used for every
image, so the grids of different images can be compared directly.

Outputs (default: outputs/approach_visualisation/segformer_feature_maps/)
    <image>_feature_maps_4x4.png   4x4 grid of the 16 channels (with channel ids)
    <image>_feature_maps_4x4_clean.png   same grid without titles (for slides)
    <image>_input_crop.png         the 512x512 crop the encoder actually sees
    selected_channels.csv          channel ids, mean activation per image

Run from the project root (4 cores, CPU is enough for a few images):
    taskset -c 0-3 python classification_models_with_val/SegFormer/visualize_segformer_feature_maps.py
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from segformer_common import Config, build_transforms, load_pretrained_encoder  # sets CPU thread caps

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

VIS_DIR = PROJECT_ROOT / "outputs" / "approach_visualisation"
DEFAULT_IMAGES = sorted((VIS_DIR / "orig_images").glob("*.jpg"))
N_CHANNELS = 16
GRID = 4
N_STACK = 12          # cards drawn in the stack view


def _normalise_channels(f, lo, hi):
    """Per-channel min-max to [0, 1] with the given per-channel bounds (shared over images)."""
    return np.clip((f - lo[:, None, None]) / (hi - lo + 1e-8)[:, None, None], 0, 1)


def _face(ax, img, matrix, cmap, origin="upper", zorder=1):
    """Draw img on the unit square mapped by a 2x3 affine matrix (pseudo-3D face)."""
    from matplotlib.transforms import Affine2D
    m = np.vstack([np.asarray(matrix, float), [0, 0, 1]])
    ax.imshow(img, cmap=cmap, vmin=0, vmax=1, extent=(0, 1, 0, 1), origin=origin,
              interpolation="nearest", transform=Affine2D(m) + ax.transData, zorder=zorder)
    corners = m @ np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [1, 1, 1, 1, 1]])
    ax.plot(corners[0], corners[1], color="k", lw=0.8, zorder=zorder + 0.5)


def draw_stack(f_norm, order, out_path, cmap, labels=True, n_total=512):
    """Feature maps as cards, one behind the other; order[0] in front."""
    n = min(N_STACK, len(order))
    S, dx, dy = 1.0, 0.11, 0.08
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k in reversed(range(n)):                                   # back to front
        c = order[k]
        _face(ax, f_norm[c], [[S, 0, k * dx], [0, S, k * dy]], cmap, zorder=2 * (n - k))
    ax.set_xlim(-0.25, S + n * dx + 0.35)
    ax.set_ylim(-0.25, S + n * dy + 0.25)
    if labels:
        h, w = f_norm.shape[1:]
        ax.text(S / 2, -0.07, f"{w}", ha="center", va="top", fontsize=12)
        ax.text(-0.06, S / 2, f"{h}", ha="right", va="center", fontsize=12)
        ax.annotate("", xy=(S + (n - 1) * dx + 0.02, (n - 1) * dy - 0.04), xytext=(S + 0.02, -0.04),
                    arrowprops=dict(arrowstyle="->", lw=1))
        ang = np.arctan2(dy, dx)
        ax.text(S + 0.02 + (n - 1) * dx / 2 + 0.07 * np.sin(ang), -0.04 + (n - 1) * dy / 2 - 0.07 * np.cos(ang),
                f"{n_total} channels", ha="center", va="center", fontsize=12, rotation=np.degrees(ang),
                rotation_mode="anchor")
    ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(out_path, dpi=250, bbox_inches="tight", transparent=True)
    plt.close(fig)


def draw_cube(f_norm, order, out_path, cmap, labels=True):
    """
    The full C x H x W tensor as a block: front face = channel order[0];
    top face = first row of every channel, right face = last column of every
    channel (channels along the depth, in the given order).
    """
    C, H, W = f_norm.shape
    stack = f_norm[order]                                           # depth order
    S, D, a = 1.0, 0.9, np.radians(35)
    dx, dy = D * np.cos(a), D * np.sin(a)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    # top face: rows = channel (front -> back), cols = width; origin lower -> channel 0 at the front edge
    _face(ax, stack[:, 0, :], [[S, dx, 0], [0, dy, S]], cmap, origin="lower")
    # right face: rows = height, cols = channel (front -> back)
    _face(ax, stack[:, :, -1].T, [[dx, 0, S], [dy, S, 0]], cmap, origin="upper")
    # front face: the chosen channel
    _face(ax, stack[0], [[S, 0, 0], [0, S, 0]], cmap, origin="upper", zorder=3)
    if labels:
        ax.text(S / 2, -0.06, f"W = {W}", ha="center", va="top", fontsize=12)
        ax.text(-0.05, S / 2, f"H = {H}", ha="right", va="center", fontsize=12, rotation=90)
        ax.text(S + dx / 2 + 0.12 * np.sin(a), dy / 2 - 0.12 * np.cos(a), f"C = {C} channels",
                ha="center", va="center", fontsize=12, rotation=np.degrees(a), rotation_mode="anchor")
    ax.set_xlim(-0.3, S + dx + 0.45); ax.set_ylim(-0.3, S + dy + 0.15)
    ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(out_path, dpi=250, bbox_inches="tight", transparent=True)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", nargs="+", type=Path, default=DEFAULT_IMAGES)
    p.add_argument("--out-dir", type=Path, default=VIS_DIR / "segformer_feature_maps")
    p.add_argument("--select", choices=["mean", "var", "first"], default="mean")
    p.add_argument("--cmap", default="viridis")
    p.add_argument("--device", default="cpu")
    p.add_argument("--n-extra-cubes", type=int, default=2,
                   help="extra cube views with the 2nd, 3rd, ... ranked channel on the front face")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.images:
        raise SystemExit("No images given / found.")
    torch.set_num_threads(4)
    cfg = Config()
    device = torch.device(args.device)
    _, eval_tf = build_transforms(cfg)

    encoder = load_pretrained_encoder(cfg.seg_checkpoint_path, device).eval()

    crops, feats = [], []
    with torch.no_grad():
        for path in args.images:
            rgb = np.array(Image.open(path).convert("RGB"))
            x = eval_tf(image=rgb)["image"].unsqueeze(0).to(device)
            last = encoder(x)[-1][0].float().cpu().numpy()          # (C, h, w)
            feats.append(last)
            # un-normalised version of the exact crop the encoder saw
            crop = x[0].cpu().numpy().transpose(1, 2, 0) * np.array(cfg.norm_std) + np.array(cfg.norm_mean)
            crops.append((np.clip(crop, 0, 1) * 255).astype(np.uint8))
            print(f"{path.name}: input {rgb.shape[1]}x{rgb.shape[0]} -> crop {cfg.image_size} -> "
                  f"last-stage features {last.shape[0]} x {last.shape[1]} x {last.shape[2]}")

    stack = np.stack(feats)                                         # (n_img, C, h, w)
    if args.select == "mean":
        score = stack.mean(axis=(0, 2, 3))
    elif args.select == "var":
        score = stack.var(axis=(2, 3)).mean(axis=0)
    else:
        score = -np.arange(stack.shape[1], dtype=float)
    channels = np.argsort(score)[::-1][:N_CHANNELS]

    # one colour scale per channel, shared over the images
    vmin = stack[:, channels].min(axis=(0, 2, 3))
    vmax = stack[:, channels].max(axis=(0, 2, 3))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path, crop, f in zip(args.images, crops, stack):
        Image.fromarray(crop).save(args.out_dir / f"{path.stem}_input_crop.png")
        for clean in (False, True):
            fig, axes = plt.subplots(GRID, GRID, figsize=(8, 8))
            for k, (ax, c) in enumerate(zip(axes.flat, channels)):
                ax.imshow(f[c], cmap=args.cmap, vmin=vmin[k], vmax=vmax[k], interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                if not clean:
                    ax.set_title(f"ch {c}", fontsize=9)
            if not clean:
                fig.suptitle(f"{path.name}: SegFormer-B3 encoder, last stage "
                             f"({f.shape[1]}x{f.shape[2]}), 16 of {f.shape[0]} channels", fontsize=11)
                fig.tight_layout()
            else:
                fig.subplots_adjust(wspace=0.04, hspace=0.04, left=0, right=1, top=1, bottom=0)
            suffix = "_clean" if clean else ""
            fig.savefig(args.out_dir / f"{path.stem}_feature_maps_4x4{suffix}.png", dpi=200)
            plt.close(fig)

    # pseudo-3D views. Per-channel colour scale shared over the images (all 512 channels);
    # depth order: selected channels first (by score), then the rest by score.
    order = np.argsort(score)[::-1]
    lo, hi = stack.min(axis=(0, 2, 3)), stack.max(axis=(0, 2, 3))
    for path, f in zip(args.images, stack):
        f_norm = _normalise_channels(f, lo, hi)
        for labels in (True, False):
            sfx = "" if labels else "_clean"
            draw_stack(f_norm, order, args.out_dir / f"{path.stem}_feature_stack{sfx}.png", args.cmap,
                       labels, n_total=f.shape[0])
            draw_cube(f_norm, order, args.out_dir / f"{path.stem}_feature_cube{sfx}.png", args.cmap, labels)
            # extra cubes with the 2nd, 3rd, ... ranked channel on the front face (rest of the order kept)
            for rank in range(1, args.n_extra_cubes + 1):
                front = order[rank]
                order_k = np.concatenate([[front], order[order != front]])
                draw_cube(f_norm, order_k, args.out_dir / f"{path.stem}_feature_cube_front_ch{front}{sfx}.png",
                          args.cmap, labels)

    table = pd.DataFrame({"channel": channels, "selection_score": score[channels]})
    for path, f in zip(args.images, stack):
        table[f"mean_activation_{path.stem}"] = f[channels].mean(axis=(1, 2))
    table.to_csv(args.out_dir / "selected_channels.csv", index=False)
    print(f"Channels ({args.select}): {channels.tolist()}")
    print(f"Saved to {args.out_dir}")


if __name__ == "__main__":
    main()
