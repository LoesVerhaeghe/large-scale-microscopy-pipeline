"""
Visualise the ViT MIL view embeddings as vector boxes.

Per image the five views (mil_data.py: global view g + quadrants t1..t4, each
padded to 512x512) go through the trained ViT-S/16 backbone of the selected
ViT MIL model (best.pt); each view gives a 384-d pooled-CLS embedding. These are
drawn as vertical rounded boxes showing dimensions 1, 2, ..., 384: the global
embedding (g) on the left, the four local embeddings (t1..t4, smaller) in a 2x2
grid on the right, in the same layout as visualize_vit_views.py.

Sanity check: the full model (tile attention, fusion, image pooling, head) is run
on the bag and its prediction is printed next to the stored predictions.csv.

Outputs (default: outputs/approach_visualisation/vit_embeddings/)
    <image>_view_embeddings.png      g + t1..t4 boxes with labels
    boxes/<image>_g.png, boxes/<image>_t<k>.png   single view boxes (teal, no label)
    boxes/<image>_image.png          image-level feature: g + tanh(local_scale) * fusion(g, attention-pooled t)
                                     (light green)
    boxes/experiment.png             inspection-level feature: mean + tanh(attention_scale) * (attention pool - mean)
                                     over the images (light orange) -> MLP head
    view_embeddings.csv              all values (one row per view)
    tile_attention.csv               the model's tile-attention weights t1..t4 per image

Run from the project root (4 cores, CPU):
    taskset -c 0-3 python classification_models_with_val/ViT_MIL/visualize_vit_embeddings.py
"""

import argparse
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
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mil_data import MEAN, STD, padded_view, tile_boxes                      # noqa: E402
from mil_model import MILModel, load_backbone, resolve_backbone_weights      # noqa: E402

VIS_DIR = PROJECT_ROOT / "outputs" / "approach_visualisation"
RUN_DIR = PROJECT_ROOT / "outputs" / "model_results" / "ViT_MIL" / "filament_abundance"
BOX_FILL, BOX_EDGE, BOX_TEXT = "#156082", "#042433", "white"
VIEW_NAMES = ["g", "t1", "t2", "t3", "t4"]
LABEL_FONTSIZE = 20          # size of the g / t1..t4 labels (numbers in the boxes stay 12)
IMAGE_STYLE = dict(fill="#A9D18E", edge="#548235", text_color="#1E3A12")        # light green: image level
EXPERIMENT_STYLE = dict(fill="#F4B183", edge="#C55A11", text_color="#4A2006")   # light orange: inspection level


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", nargs="+", type=Path, default=sorted((VIS_DIR / "orig_images").glob("*.jpg")))
    p.add_argument("--experiment", default="M192232")
    p.add_argument("--run-dir", type=Path, default=RUN_DIR)
    p.add_argument("--out-dir", type=Path, default=VIS_DIR / "vit_embeddings")
    p.add_argument("--decimals", type=int, default=2)
    p.add_argument("--local-scale", type=float, default=0.75, help="size of t-boxes relative to the g-box")
    return p.parse_args()


def fmt(v, decimals):
    return f"{v:.{decimals}f}".replace("-", "\u2212")


def draw_box(ax, x, y, values, scale=1.0, label=None, decimals=2, show=(0, 1, -1),
             fill=BOX_FILL, edge=BOX_EDGE, text_color=BOX_TEXT):
    """Vector box with its lower-left corner at (x, y); returns (width, height)."""
    entries = [fmt(values[i], decimals) for i in show[:-1]] + ["\u22ee", fmt(values[show[-1]], decimals)]
    W, step = 1.0 * scale, 0.55 * scale
    H = len(entries) * step + 0.25 * scale
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle=f"round,pad=0,rounding_size={0.12 * scale}",
                                fc=fill, ec=edge, lw=2))
    for k, txt in enumerate(entries):
        dots = txt == "\u22ee"
        ax.text(x + W / 2, y + H - 0.12 * scale - step * (k + 0.5), txt, ha="center", va="center",
                color=text_color, fontsize=(15 if dots else 12) * scale, fontweight="bold" if dots else "normal")
    if label:
        ax.text(x + W / 2, y - 0.08 * scale, label, ha="center", va="top", fontsize=LABEL_FONTSIZE * scale,
                fontstyle="italic")
    return W, H


def save_single_box(values, path, decimals, **style):
    fig, ax = plt.subplots(figsize=(1.1, 2.2))
    W, H = draw_box(ax, 0, 0, values, decimals=decimals, **style)
    ax.set_xlim(-0.05, W + 0.05); ax.set_ylim(-0.05, H + 0.05)
    ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(path, dpi=300, bbox_inches="tight", transparent=True, pad_inches=0.02)
    plt.close(fig)


def save_view_figure(feats, path, decimals, s):
    """g (scale 1) left, t1..t4 (scale s) as 2x2 grid right, vertically centred."""
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    _, Hg = draw_box(ax, 0, 0, feats[0], 1.0, None, decimals)              # measure only
    ax.cla()
    gap_x, gap_y, label_h = 0.25 * s, 0.6 * s, 0.5
    Ht = Hg * s
    grid_h = 2 * Ht + gap_y
    total_h = max(Hg, grid_h)
    yg = (total_h - Hg) / 2
    draw_box(ax, 0, yg, feats[0], 1.0, "g", decimals)
    x0 = 1.0 + 0.6
    for k in range(4):                                                     # tile_boxes order: r0c0, r0c1, r1c0, r1c1
        r, c = divmod(k, 2)
        draw_box(ax, x0 + c * (s + gap_x), total_h - (r + 1) * Ht - r * gap_y, feats[k + 1], s,
                 f"t{k + 1}", decimals)
    ax.set_xlim(-0.1, x0 + 2 * s + gap_x + 0.1)
    ax.set_ylim(-label_h, total_h + 0.1)
    ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(path, dpi=300, bbox_inches="tight", transparent=True, pad_inches=0.03)
    plt.close(fig)


def main():
    args = parse_args()
    torch.set_num_threads(4)
    ckpt = torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=True)
    n_out = len(ckpt["task"]["names"]) if isinstance(ckpt.get("task"), dict) and "names" in ckpt["task"] else 3
    model = MILModel(n_out, load_backbone(resolve_backbone_weights()))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    views = []
    for path in args.images:
        image = Image.open(path).convert("RGB")
        crops = [image] + [image.crop(b) for b in tile_boxes(*image.size)]
        views.append(torch.stack([to_tensor(padded_view(c)) for c in crops]))
    views = torch.stack(views)                                             # (n_img, 5, 3, 512, 512)

    with torch.no_grad():
        feats = model.encode(views.flatten(0, 1)).reshape(len(views), 5, -1).numpy()
        logits, tile_w, image_w = model(views, torch.zeros(len(views), dtype=torch.long), 1,
                                        return_attention=True)
        # image- and inspection-level features, exactly as in MILModel.forward
        f_t = torch.from_numpy(feats)
        g, tiles = f_t[:, 0], f_t[:, 1:]
        local = (tiles * model.tile_attention(tiles).softmax(1).unsqueeze(-1)).sum(1)
        image_feat = g + model.local_scale.tanh() * model.fusion(torch.cat((g, local), dim=-1))
        w_img = model.image_attention(image_feat).softmax(0)
        mean = image_feat.mean(0)
        exp_feat = mean + model.attention_scale.tanh() * ((image_feat * w_img.unsqueeze(-1)).sum(0) - mean)
        check = model.head(exp_feat[None])
    if not torch.allclose(check, logits, atol=1e-4):
        raise RuntimeError(f"Recomputed inspection feature does not reproduce the logits: {check} vs {logits}")
    image_feat, exp_feat = image_feat.numpy(), exp_feat.numpy()
    probs = logits.softmax(-1)[0].numpy()
    print(f"tanh(local_scale) = {model.local_scale.tanh().item():.3f}, "
          f"tanh(attention_scale) = {model.attention_scale.tanh().item():.3f}, "
          f"image attention = {np.round(image_w[0].numpy(), 3).tolist()}")

    out = args.out_dir
    (out / "boxes").mkdir(parents=True, exist_ok=True)
    rows, att = [], []
    for path, f, w in zip(args.images, feats, tile_w.numpy()):
        save_view_figure(f, out / f"{path.stem}_view_embeddings.png", args.decimals, args.local_scale)
        for name, v in zip(VIEW_NAMES, f):
            save_single_box(v, out / "boxes" / f"{path.stem}_{name}.png", args.decimals)
            rows.append({"image": path.stem, "view": name, **dict(enumerate(v))})
        att.append({"image": path.stem, **{f"t{k + 1}": w[k] for k in range(4)}})
        print(f"{path.name}: view embeddings {f.shape}, range {f.min():.2f} .. {f.max():.2f}; "
              f"tile attention t1..t4 = {np.round(w, 3).tolist()}")
    for path, v in zip(args.images, image_feat):
        save_single_box(v, out / "boxes" / f"{path.stem}_image.png", args.decimals, **IMAGE_STYLE)
        rows.append({"image": path.stem, "view": "image (g + fused local)", **dict(enumerate(v))})
    save_single_box(exp_feat, out / "boxes" / "experiment.png", args.decimals, **EXPERIMENT_STYLE)
    rows.append({"image": args.experiment, "view": "inspection (pooled images)", **dict(enumerate(exp_feat))})
    pd.DataFrame(rows).to_csv(out / "view_embeddings.csv", index=False)
    pd.DataFrame(att).to_csv(out / "tile_attention.csv", index=False)

    names = ckpt["task"]["names"] if isinstance(ckpt.get("task"), dict) else ["Matig", "Veel", "Zeer veel"]
    print("Model prediction (recomputed): " + ", ".join(f"{n} {p:.4f}" for n, p in zip(names, probs)))
    pred_csv = args.run_dir / "predictions.csv"
    if pred_csv.exists():
        stored = pd.read_csv(pred_csv).set_index("experiment_id")
        if args.experiment in stored.index:
            r = stored.loc[args.experiment]
            print("Stored predictions.csv:        " + ", ".join(f"{n} {r[f'p_{n}']:.4f}" for n in names))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
