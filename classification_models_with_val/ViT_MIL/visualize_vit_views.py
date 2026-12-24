"""
Visualise the five views per image that the ViT MIL model gets
(mil_data.py: global view + complete, non-overlapping 2x2 grid of quadrants;
every view is shrunk aspect-preserving into 512x512 and padded with the
ImageNet mean colour).

Two layouts per image, each with the full image on the left and the 2x2 quadrants
on the right, separated by a gap:
    <image>_views.png         the original image and its quadrants (cut only)
    <image>_views_model.png   the exact model inputs: padded 512x512 global view +
                              four padded 512x512 quadrant views
In both, the full / global image is scaled to the height of the 2x2 grid.

Single views (for slides) in views/:
    <image>_quadrant_r<row>_c<col>.png        cut only (original resolution)
    <image>_global_model.png, <image>_quadrant_r<row>_c<col>_model.png   exact 512x512 inputs

Outputs: outputs/approach_visualisation/vit_views/

Run from the project root:
    taskset -c 0-3 python classification_models_with_val/ViT_MIL/visualize_vit_views.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mil_data import padded_view, tile_boxes  # the model's own view construction

VIS_DIR = PROJECT_ROOT / "outputs" / "approach_visualisation"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", nargs="+", type=Path, default=sorted((VIS_DIR / "orig_images").glob("*.jpg")))
    p.add_argument("--out-dir", type=Path, default=VIS_DIR / "vit_views")
    p.add_argument("--gap", type=int, default=24, help="white space between the quadrants (px)")
    p.add_argument("--side-gap", type=int, default=80, help="white space between full image and grid (px)")
    p.add_argument("--transparent", action="store_true", help="transparent background instead of white")
    return p.parse_args()


def compose(full, quads, gap, side_gap, transparent):
    """full image (scaled to grid height) | 2x2 grid of quads (all quads same size)."""
    qw, qh = quads[0].size
    grid_w, grid_h = 2 * qw + gap, 2 * qh + gap
    scale = grid_h / full.height
    full = full.resize((round(full.width * scale), grid_h), Image.Resampling.LANCZOS)
    bg = (255, 255, 255, 0) if transparent else (255, 255, 255, 255)
    canvas = Image.new("RGBA", (full.width + side_gap + grid_w, grid_h), bg)
    canvas.paste(full.convert("RGBA"), (0, 0))
    x0 = full.width + side_gap
    for k, q in enumerate(quads):                       # tile_boxes order: r0c0, r0c1, r1c0, r1c1
        r, c = divmod(k, 2)
        canvas.paste(q.convert("RGBA"), (x0 + c * (qw + gap), r * (qh + gap)))
    return canvas


def main():
    args = parse_args()
    out = args.out_dir
    (out / "views").mkdir(parents=True, exist_ok=True)
    for path in args.images:
        image = Image.open(path).convert("RGB")
        boxes = tile_boxes(*image.size)
        quads = [image.crop(b) for b in boxes]
        global_model = padded_view(image)
        quads_model = [padded_view(q) for q in quads]

        compose(image, quads, args.gap, args.side_gap, args.transparent).save(out / f"{path.stem}_views.png")
        compose(global_model, quads_model, args.gap, args.side_gap, args.transparent).save(
            out / f"{path.stem}_views_model.png")

        global_model.save(out / "views" / f"{path.stem}_global_model.png")
        for k, (q, qm) in enumerate(zip(quads, quads_model)):
            r, c = divmod(k, 2)
            q.save(out / "views" / f"{path.stem}_quadrant_r{r}_c{c}.png")
            qm.save(out / "views" / f"{path.stem}_quadrant_r{r}_c{c}_model.png")

        content = np.array(global_model).any(axis=2)   # rough check of padding size
        print(f"{path.name}: {image.width}x{image.height} -> quadrants {quads[0].width}x{quads[0].height} "
              f"(boxes {boxes}); model views 512x512, image content "
              f"{Image.open(path).width * 512 // max(image.size)}x{image.height * 512 // max(image.size)} + padding")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
