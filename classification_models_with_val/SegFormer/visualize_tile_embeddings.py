"""
Visualise SegFormer tile embeddings as coloured strips (SegFormer MIL tiles mode).

Per image: the 512x512 tiles (segformer_common.tile_starts, as in
visualize_image_tiles.py) go through the frozen MiT-B3 encoder; the last stage
(512 x 16 x 16) is global-average-pooled to one 512-d embedding per tile. The
tile embeddings are averaged into the image embedding, and the image embeddings
of the experiment are averaged (mean MIL pooling) into the experiment embedding
that the MLP head classifies.

Each embedding is drawn as a strip of 512 cells (dimension 0 left -> 511 right),
with a diverging colour map centred on 0 (blue = negative, red = positive) and
one symmetric colour scale shared by all strips.

Note: computed here in fp32 on the CPU; the training cache used fp16 autocast on
the GPU, so values can differ in the 3rd decimal.

Outputs (default: outputs/approach_visualisation/segformer_tile_embeddings/)
    <image>_tile_embeddings.png      tile strips + image embedding, labelled, with colour bar
    overview_embeddings.png          image embeddings of all images + experiment embedding
    colorbar.png                     colour bar on its own
    strips/<image>_tile_r<row>_c<col>.png, strips/<image>_image.png,
    strips/experiment.png            clean strips (no text, for slides)
    embeddings.csv                   all values (one row per strip, 512 columns)

Run from the project root (4 cores):
    taskset -c 0-3 python classification_models_with_val/SegFormer/visualize_tile_embeddings.py
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from segformer_common import Config, load_pretrained_encoder, tile_starts  # sets CPU thread caps

import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from matplotlib.colors import Normalize
from PIL import Image

VIS_DIR = PROJECT_ROOT / "outputs" / "approach_visualisation"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", nargs="+", type=Path, default=sorted((VIS_DIR / "orig_images").glob("*.jpg")))
    p.add_argument("--experiment", default="M192232", help="name used for the experiment strip")
    p.add_argument("--out-dir", type=Path, default=VIS_DIR / "segformer_tile_embeddings")
    p.add_argument("--cmap", default="RdBu_r")
    p.add_argument("--vmax", type=float, default=None, help="colour scale -vmax..vmax (default: max |value|)")
    p.add_argument("--cell-width", type=int, default=2, help="clean strips: pixels per dimension")
    p.add_argument("--strip-height", type=int, default=40, help="clean strips: height in pixels")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def save_clean_strip(values, path, cmap, norm, cell_width, height):
    rgb = (cmap(norm(values))[:, :3] * 255).astype(np.uint8)                 # (512, 3)
    strip = np.repeat(np.repeat(rgb[None], height, axis=0), cell_width, axis=1)
    Image.fromarray(strip).save(path)


VECTOR_FILL = "#156082"
VECTOR_EDGE = "#042433"
IMAGE_FILL, IMAGE_EDGE, IMAGE_TEXT = "#A9D18E", "#548235", "#1E3A12"   # light green: image embeddings
EXPERIMENT_STYLES = {                                                   # experiment embedding
    "": dict(fill="#F4B183", edge="#C55A11", text_color="#4A2006"),          # light orange (default)
    "_purple": dict(fill="#C9B3E6", edge="#7030A0", text_color="#2E1145"),   # light purple
}


def save_vector_box(values, path, show=(0, 1, -1), decimals=2, title=None,
                    fill=VECTOR_FILL, edge=VECTOR_EDGE, text_color="white"):
    """
    An embedding drawn as a vertical rounded box (as in transformer / MIL diagrams):
    the values of the dimensions in `show` with a vertical ellipsis before the last one.
    """
    from matplotlib.patches import FancyBboxPatch
    entries = [f"{values[i]:.{decimals}f}".replace("-", "\u2212") for i in show[:-1]]
    entries += ["\u22ee", f"{values[show[-1]]:.{decimals}f}".replace("-", "\u2212")]
    n = len(entries)
    W, step = 1.0, 0.55
    H = n * step + 0.25
    fig, ax = plt.subplots(figsize=(1.1, 0.45 * n + 0.4 + (0.3 if title else 0)))
    ax.add_patch(FancyBboxPatch((0, 0), W, H, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fill, ec=edge, lw=2))
    for k, txt in enumerate(entries):
        ax.text(W / 2, H - 0.12 - step * (k + 0.5), txt, ha="center", va="center", color=text_color,
                fontsize=15 if txt == "\u22ee" else 12, fontweight="bold" if txt == "\u22ee" else "normal")
    if title:
        ax.text(W / 2, H + 0.1, title, ha="center", va="bottom", fontsize=10)
    ax.set_xlim(-0.05, W + 0.05)
    ax.set_ylim(-0.05, H + (0.45 if title else 0.05))
    ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(path, dpi=300, bbox_inches="tight", transparent=True, pad_inches=0.02)
    plt.close(fig)


def draw_strips(ax, rows, labels, cmap, norm):
    ax.imshow(np.stack(rows), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(rows)), labels)
    ax.set_xticks([0, 127, 255, 383, 511], ["0", "127", "255", "383", "511"])
    ax.tick_params(length=0)
    for y in np.arange(len(rows) - 1) + 0.5:                                # thin white separators
        ax.axhline(y, color="white", lw=3)
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    args = parse_args()
    torch.set_num_threads(4)
    cfg = Config()
    device = torch.device(args.device)
    encoder = load_pretrained_encoder(cfg.seg_checkpoint_path, device).eval()
    normalise = A.Compose([A.PadIfNeeded(min_height=cfg.image_size, min_width=cfg.image_size),
                           A.Normalize(mean=cfg.norm_mean, std=cfg.norm_std), ToTensorV2()])
    size = cfg.image_size

    per_image = {}                                   # name -> (tile embeddings (n, 512), tile labels)
    with torch.no_grad():
        for path in args.images:
            x = normalise(image=np.array(Image.open(path).convert("RGB")))["image"]
            h, w = x.shape[1:]
            pos = [(r, c, y, xx) for r, y in enumerate(tile_starts(h, size))
                   for c, xx in enumerate(tile_starts(w, size))]
            tiles = torch.stack([x[:, y:y + size, xx:xx + size] for _, _, y, xx in pos]).to(device)
            emb = encoder(tiles)[-1].mean(dim=(2, 3)).cpu().numpy()
            per_image[path.stem] = (emb, [f"tile r{r} c{c}" for r, c, _, _ in pos])
            print(f"{path.name}: {len(pos)} tiles -> embeddings {emb.shape}, "
                  f"range {emb.min():.2f} .. {emb.max():.2f}")

    image_emb = {k: e.mean(axis=0) for k, (e, _) in per_image.items()}
    exp_emb = np.mean(list(image_emb.values()), axis=0)

    vmax = args.vmax or float(max(np.abs(e).max() for e, _ in per_image.values()))
    norm = Normalize(-vmax, vmax)
    cmap = plt.get_cmap(args.cmap)

    out = args.out_dir
    (out / "strips").mkdir(parents=True, exist_ok=True)
    records = []
    strip_kw = dict(cmap=cmap, norm=norm, cell_width=args.cell_width, height=args.strip_height)

    for name, (emb, labels) in per_image.items():
        for e, lab in zip(emb, labels):
            save_clean_strip(e, out / "strips" / f"{name}_{lab.replace(' ', '_')}.png", **strip_kw)
            records.append({"strip": f"{name} {lab}", **dict(enumerate(e))})
        save_clean_strip(image_emb[name], out / "strips" / f"{name}_image.png", **strip_kw)
        records.append({"strip": f"{name} image (mean of tiles)", **dict(enumerate(image_emb[name]))})

        n = len(emb)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 0.45 * (n + 1) + 1.6),
                                       gridspec_kw=dict(height_ratios=[n, 1], hspace=0.5))
        draw_strips(ax1, list(emb), labels, cmap, norm)
        ax1.set_xticks([])
        ax1.set_title(f"{name}: SegFormer tile embeddings (512 dimensions each)", fontsize=11)
        draw_strips(ax2, [image_emb[name]], ["image (mean)"], cmap, norm)
        ax2.set_xlabel("embedding dimension")
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=[ax1, ax2], fraction=0.025, pad=0.02,
                     label="value")
        fig.savefig(out / f"{name}_tile_embeddings.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    save_clean_strip(exp_emb, out / "strips" / "experiment.png", **strip_kw)
    records.append({"strip": f"{args.experiment} experiment (mean of images)", **dict(enumerate(exp_emb))})

    names = list(image_emb)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 0.45 * (len(names) + 1) + 1.6),
                                   gridspec_kw=dict(height_ratios=[len(names), 1], hspace=0.5))
    draw_strips(ax1, [image_emb[k] for k in names], names, cmap, norm)
    ax1.set_xticks([])
    ax1.set_title(f"{args.experiment}: image embeddings (mean of tile embeddings)", fontsize=11)
    draw_strips(ax2, [exp_emb], ["experiment (mean)"], cmap, norm)
    ax2.set_xlabel("embedding dimension")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=[ax1, ax2], fraction=0.025, pad=0.02,
                 label="value")
    fig.savefig(out / "overview_embeddings.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 0.5))
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax, orientation="horizontal")
    fig.savefig(out / "colorbar.png", dpi=250, bbox_inches="tight", transparent=True)
    plt.close(fig)

    # vector-box style (values of dim 1, 2, ..., 512); tiles teal, image embeddings light green
    (out / "vectors").mkdir(exist_ok=True)
    for name, (emb, labels) in per_image.items():
        for e, lab in zip(emb, labels):
            save_vector_box(e, out / "vectors" / f"{name}_{lab.replace(' ', '_')}.png")
        save_vector_box(image_emb[name], out / "vectors" / f"{name}_image.png",
                        fill=IMAGE_FILL, edge=IMAGE_EDGE, text_color=IMAGE_TEXT)
    for sfx, style in EXPERIMENT_STYLES.items():
        save_vector_box(exp_emb, out / "vectors" / f"experiment{sfx}.png", **style)

    pd.DataFrame(records).set_index("strip").to_csv(out / "embeddings.csv")
    print(f"Colour scale: -{vmax:.2f} .. {vmax:.2f}\nSaved to {out}")


if __name__ == "__main__":
    main()
