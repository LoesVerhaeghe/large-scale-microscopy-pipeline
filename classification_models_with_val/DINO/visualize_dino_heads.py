#!/usr/bin/env python3
"""Attention maps of the six heads (and their mean) of the DINO teacher used for the DINO models.

Model: the DINO ViT-S/8 teacher of
    data/analysis/DinoV1/output/microscopyDINOPhaseContrast_Pretrained/checkpoint0500.pth
(official DINO ImageNet weights, further pretrained on the phase-contrast images).
Preprocessing and attention are identical to the cached embeddings that the DINO models use
(data/analysis/mergedModels/DINO/dino_model.py, FrozenDINOEncoder; dino_data.py, image_transform):
    RGB -> 512 x 512 bicubic (aspect ratio not kept) -> ImageNet mean/std normalisation
    -> last block, attention of the CLS token to the 64 x 64 patch tokens, normalised to sum 1
    -> per head (0..5) and the mean over the six heads.

Images (10):
  * the six images of data/analysis/DinoV1/output/attentionHeads_Loes, on which the heads were
    chosen (by their index in the phase-contrast rows of the DINO pretraining CSV)
    -> <out>/used_for_head_decision/
  * four extra images from the train sheets (one per class: filament abundance Matig / Zeer veel,
    floc structure Compact / Diffuus), drawn with a fixed seed
    -> <out>/additional_examples/
No test images: every image is checked against the test sheets of all split workbooks.

Per image: <name>.png and <name>.pdf (original + 6 heads + mean), and <name>_maps.npz
(attention maps, 7 x 64 x 64, each summing to 1). On a rerun, the maps are read from these npz
files and the model is not loaded (only for images without an npz, or with --recompute), so the
figures can be restyled without a GPU.
manifest.csv lists every image, its path and its split membership.

Run from the project root (CPU capped at 4 cores):
    CUDA_VISIBLE_DEVICES=2 taskset -c 0-3 python classification_models_with_val/DINO/visualize_dino_heads.py
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DINO_ROOT = PROJECT_ROOT / "data" / "analysis" / "DinoV1"
CHECKPOINT = DINO_ROOT / "output" / "microscopyDINOPhaseContrast_Pretrained" / "checkpoint0500.pth"
PRETRAIN_CSV = DINO_ROOT / "microscopyClassificationsV2_OCR_clean.csv"
HEAD_DECISION_DIR = DINO_ROOT / "output" / "attentionHeads_Loes"
SPLIT_DIR = PROJECT_ROOT / "outputs" / "data_exploration" / "train_val_test_splits"
OUT_DIR = PROJECT_ROOT / "outputs" / "model_results" / "DINO" / "attention_heads"

IMAGE_SIZE, PATCH_SIZE, N_HEADS = 512, 8, 6
MAP_SIDE = IMAGE_SIZE // PATCH_SIZE
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DPI = 400          # PNG resolution; the PDF is vector apart from the images
TITLE_SIZE = 16    # panel titles, in points
P_LOW, P_HIGH = 1, 99  # per-panel colour scale: 1st percentile = low, 99th percentile = high
PANEL_W = 3.8     # width of one image panel, in inches (figure is about 17 inch wide)
EXTRA = [("filamentabundance_train_val_test_split_majority", "Matig"),
         ("filamentabundance_train_val_test_split_majority", "Zeer veel"),
         ("flocstructure_train_val_test_split", "Compact"),
         ("flocstructure_train_val_test_split", "Diffuus")]


def rel_key(path):
    """Path below the data root, so that differently mounted copies of an image match."""
    return str(path).split("Aquafin_data_cleaned/")[-1]


def load_teacher(device):
    sys.path.insert(0, str(DINO_ROOT / "dino"))
    import vision_transformer as vits
    model = vits.vit_small(patch_size=PATCH_SIZE, num_classes=0)
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    weights = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in saved["teacher"].items()
               if k.removeprefix("module.").startswith("backbone.")}
    model.load_state_dict(weights, strict=True)
    return model.requires_grad_(False).eval().to(device)


TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


@torch.no_grad()
def attention_maps(model, image, device):
    """[7, 64, 64]: heads 0..5 and their mean, each normalised to sum 1 (as in FrozenDINOEncoder)."""
    attention = model.get_last_selfattention(TRANSFORM(image).unsqueeze(0).to(device))  # [1, 6, 4097, 4097]
    raw = attention[0, :, 0, 1:].float()                                                  # CLS -> patches
    maps = torch.cat((raw, raw.mean(0, keepdim=True)))
    maps = maps / maps.sum(1, keepdim=True).clamp_min(1e-8)
    return maps.reshape(N_HEADS + 1, MAP_SIDE, MAP_SIDE).cpu().numpy()


def split_index():
    """relative image path -> set of (workbook, sheet)."""
    index = {}
    for workbook in sorted(glob.glob(str(SPLIT_DIR / "*.xlsx"))):
        name = Path(workbook).stem.split("_train_val_test")[0]
        for sheet, frame in pd.read_excel(workbook, sheet_name=None).items():
            if "resolved_image_path" in frame:
                for path in frame.resolved_image_path.astype(str):
                    index.setdefault(rel_key(path), set()).add(f"{name}:{sheet}")
    return index


def resolve(path):
    """The CSV holds paths of the original data mount; fall back to the project data folder."""
    if os.path.isfile(path):
        return path
    candidate = PROJECT_ROOT / "data" / "Aquafin_data_cleaned" / rel_key(path)
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError(path)


def head_decision_images():
    frame = pd.read_csv(PRETRAIN_CSV)
    phase = frame[frame.classification_category.astype(str).str.strip().eq("Phase Contrast")
                  & frame.status.astype(str).str.strip().eq("ok")]
    paths = phase.resolved_image_path.dropna().tolist()  # same order as save_attention_heads_small.py
    images = []
    for name in sorted(os.listdir(HEAD_DECISION_DIR)):
        if not name.endswith(".png"):
            continue
        index = int(name[:5])
        path = paths[index]
        if Path(path).stem not in name:
            raise ValueError(f"{name}: index {index} points to {path}")
        images.append({"name": f"{index:05d}_{Path(path).stem}", "path": resolve(path),
                       "group": "used_for_head_decision", "label": ""})
    return images


def extra_images(exclude, seed):
    rng = np.random.default_rng(seed)
    images = []
    for workbook, label in EXTRA:
        train = pd.read_excel(SPLIT_DIR / f"{workbook}.xlsx", sheet_name="train")
        rows = train[(train.label == label) & ~train.resolved_image_path.map(rel_key).isin(exclude)]
        row = rows.iloc[int(rng.integers(len(rows)))]
        target = "filament abundance" if "filament" in workbook else "floc structure"
        images.append({"name": f"{Path(row.resolved_image_path).stem}_{label.replace(' ', '_')}",
                       "path": resolve(row.resolved_image_path), "group": "additional_examples",
                       "label": f"{target}: {label}"})
    return images


def overlay(axis, image, attention_map, title):
    """Image at its original aspect ratio, with the attention map (percentile scaled) on top.

    The map is stretched back from the 512 x 512 square to the image shape. The overlay is fully
    transparent at the lowest attention and becomes more opaque with attention, so the image
    is shown untinted where attention is low.
    """
    height, width = image.shape[:2]
    upsampled = F.interpolate(torch.from_numpy(attention_map)[None, None], size=(height, width),
                              mode="bilinear", align_corners=False)[0, 0].numpy()
    # Percentile scaling per panel: the few extremely strong patches saturate at "high" instead
    # of pushing all other attention to the bottom of the scale (computed on the 64 x 64 map).
    low, high = np.percentile(attention_map, (P_LOW, P_HIGH))
    scaled = np.clip((upsampled - low) / max(high - low, 1e-12), 0, 1)
    colours = plt.get_cmap("inferno")(scaled)
    colours[..., 3] = 0.85 * scaled
    axis.imshow(image)
    axis.imshow(colours)
    axis.set_title(title, fontsize=TITLE_SIZE)
    axis.axis("off")


def make_figure(entry, maps, out_dir):
    with Image.open(entry["path"]) as opened:
        image = opened.convert("RGB")
    # Draw the image at the pixel width a panel gets at DPI (no visible loss), instead of
    # letting matplotlib resample the full-resolution image seven times.
    panel_pixels = round(PANEL_W * DPI)
    if image.width > panel_pixels:
        image = image.resize((panel_pixels, round(image.height * panel_pixels / image.width)),
                             Image.Resampling.LANCZOS)
    image = np.asarray(image)
    height, width = image.shape[:2]

    # Fixed layout in inches: 2 x 4 panels with small gaps, a title strip above each row and a
    # colour bar on the right. The figure size follows from the image aspect ratio, so there
    # is no leftover white space between the rows.
    panel_h = PANEL_W * height / width
    title_h, gap_x, gap_y, margin = 0.45, 0.08, 0.08, 0.05
    bar_gap, bar_w, bar_labels = 0.25, 0.22, 1.05
    fig_w = margin + 4 * PANEL_W + 3 * gap_x + bar_gap + bar_w + bar_labels
    fig_h = margin + 2 * (title_h + panel_h) + gap_y + margin
    figure = plt.figure(figsize=(fig_w, fig_h))
    axes = []
    for row in range(2):
        bottom = margin + (1 - row) * (panel_h + title_h + gap_y)
        for column in range(4):
            left = margin + column * (PANEL_W + gap_x)
            axes.append(figure.add_axes((left / fig_w, bottom / fig_h, PANEL_W / fig_w, panel_h / fig_h)))
    bar_left = margin + 4 * PANEL_W + 3 * gap_x + bar_gap
    bar_h = 0.7 * (fig_h - 2 * margin)
    bar_axis = figure.add_axes((bar_left / fig_w, (fig_h - bar_h) / 2 / fig_h, bar_w / fig_w, bar_h / fig_h))

    axes[0].imshow(image)
    axes[0].set_title("Original", fontsize=TITLE_SIZE)
    axes[0].axis("off")
    for head in range(N_HEADS):
        overlay(axes[head + 1], image, maps[head], f"Head {head}")
    overlay(axes[N_HEADS + 1], image, maps[N_HEADS], "Mean of heads")
    # Each map is scaled on its own panel (1st-99th percentile), so the colour shows relative attention
    # within that panel (low -> high), not an absolute value comparable between panels.
    colour_bar = figure.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="inferno"),
                                 cax=bar_axis, ticks=[0, 1])
    colour_bar.ax.set_yticklabels(["low", "high"], fontsize=TITLE_SIZE - 2)
    colour_bar.set_label("Relative attention", fontsize=TITLE_SIZE)
    stem = out_dir / entry["name"]
    figure.savefig(f"{stem}.png", dpi=DPI)
    figure.savefig(f"{stem}.pdf")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0, help="Seed for drawing the four extra images")
    parser.add_argument("--recompute", action="store_true",
                        help="Recompute the attention maps with the model even if <name>_maps.npz exists")
    parser.add_argument("--only", help="Only make the figures of images whose name starts with this text")
    args = parser.parse_args()
    torch.set_num_threads(4)

    splits = split_index()
    images = head_decision_images()
    images += extra_images({rel_key(e["path"]) for e in images}, args.seed)
    for entry in images:
        entry["splits"] = ";".join(sorted(splits.get(rel_key(entry["path"]), []))) or "not in any split"
        if ":test" in entry["splits"]:
            raise ValueError(f"{entry['name']} is a test image ({entry['splits']})")

    if args.only:
        images = [entry for entry in images if entry["name"].startswith(args.only)]
    model = None
    for entry in images:
        out_dir = args.out / entry["group"]
        out_dir.mkdir(parents=True, exist_ok=True)
        npz = out_dir / f"{entry['name']}_maps.npz"
        if npz.is_file() and not args.recompute:
            maps, source = np.load(npz)["maps"], "maps from npz"
        else:
            model = model or load_teacher(torch.device(args.device))  # only loaded when needed
            with Image.open(entry["path"]) as opened:
                maps, source = attention_maps(model, opened.convert("RGB"), args.device), "maps from model"
            np.savez_compressed(npz, maps=maps.astype(np.float32),
                                names=np.array([f"head{h}" for h in range(N_HEADS)] + ["mean"]))
        make_figure(entry, maps, out_dir)
        print(f"{entry['group']}/{entry['name']}  [{entry['splits']}]  ({source})", flush=True)
    if not args.only:  # keep the full manifest when only a few figures are redrawn
        pd.DataFrame(images).to_csv(args.out / "manifest.csv", index=False)
    print(f"Saved {len(images)} figures in {args.out}")


if __name__ == "__main__":
    main()
