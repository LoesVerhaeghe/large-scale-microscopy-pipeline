"""
Cut images into the 512x512 tiles used by the SegFormer MIL tiles mode
(segformer_common.tile_starts: ceil(size / 512) tiles per axis that exactly span
the image, overlapping where the size is not a multiple of 512; e.g.
1360x1024 -> 3 x 2 tiles, 88 px horizontal overlap) and lay them out as a grid
with a white gap between the tiles.

Outputs (default: outputs/approach_visualisation/image_tiles/)
    <image>_tiled.png                    the tiles in their grid, separated by a gap
    tiles/<image>_tile_r<row>_c<col>.png every tile on its own

Run from the project root:
    taskset -c 0-3 python classification_models_with_val/SegFormer/visualize_image_tiles.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from segformer_common import tile_starts  # same tiling as the model

VIS_DIR = PROJECT_ROOT / "outputs" / "approach_visualisation"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", nargs="+", type=Path, default=sorted((VIS_DIR / "orig_images").glob("*.jpg")))
    p.add_argument("--out-dir", type=Path, default=VIS_DIR / "image_tiles")
    p.add_argument("--tile-size", type=int, default=512)
    p.add_argument("--gap", type=int, default=24, help="white space between tiles, in pixels")
    p.add_argument("--transparent", action="store_true", help="transparent gap instead of white")
    return p.parse_args()


def main():
    args = parse_args()
    size, gap = args.tile_size, args.gap
    (args.out_dir / "tiles").mkdir(parents=True, exist_ok=True)
    for path in args.images:
        img = np.array(Image.open(path).convert("RGB"))
        h, w = img.shape[:2]
        ys, xs = tile_starts(h, size), tile_starts(w, size)
        canvas_h, canvas_w = len(ys) * size + (len(ys) - 1) * gap, len(xs) * size + (len(xs) - 1) * gap
        canvas = np.zeros((canvas_h, canvas_w, 4), np.uint8)
        if not args.transparent:
            canvas[:] = 255
        for r, y in enumerate(ys):
            for c, x in enumerate(xs):
                tile = img[y:y + size, x:x + size]
                Image.fromarray(tile).save(args.out_dir / "tiles" / f"{path.stem}_tile_r{r}_c{c}.png")
                oy, ox = r * (size + gap), c * (size + gap)
                canvas[oy:oy + tile.shape[0], ox:ox + tile.shape[1], :3] = tile
                canvas[oy:oy + tile.shape[0], ox:ox + tile.shape[1], 3] = 255
        Image.fromarray(canvas).save(args.out_dir / f"{path.stem}_tiled.png")
        print(f"{path.name}: {w}x{h} -> {len(xs)} x {len(ys)} tiles at x={xs.tolist()}, y={ys.tolist()}")
    print(f"Saved to {args.out_dir}")


if __name__ == "__main__":
    main()
