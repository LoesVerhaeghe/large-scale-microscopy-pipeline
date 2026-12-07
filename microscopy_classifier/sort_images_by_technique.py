"""
Sort microscopy images into folders per microscopy technique / staining,
based on keywords in their caption.

Categories (case-insensitive substring match on image_caption):
    phase_contrast : 'fasecontrast', but NOT if 'polarisatie' / 'polarisator' also occurs
    sudan          : 'sudan'
    gram           : 'gram'
    neisser        : 'neisser'
    dark_field     : 'donkerveld'
    bright_field   : 'helderveld', but NOT if 'gram' / 'neisser' / 'sudan' also occurs

Images whose caption matches more than one category are skipped.
Output file names are '<docfolder>__<original name>' because names like
foto_001.jpeg are not unique across documents.

Usage:
    python microscopy_classifier/sort_images_by_technique.py
    python microscopy_classifier/sort_images_by_technique.py --symlink
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

DEFAULT_XLSX = "data/captions2/fotobijlage_cleaned_checked.xlsx"
DEFAULT_OUT = "microscopy_classifier/images_per_technique"


def categorize(caption: str) -> list[str]:
    c = caption.lower()
    has = lambda *words: any(w in c for w in words)

    cats = []
    if has("fasecontrast") and not has("polarisatie", "polarisator"):
        cats.append("phase_contrast")
    if has("sudan"):
        cats.append("sudan")
    if has("gram"):
        cats.append("gram")
    if has("neisser"):
        cats.append("neisser")
    if has("donkerveld"):
        cats.append("dark_field")
    if has("helderveld") and not has("gram", "neisser", "sudan"):
        cats.append("bright_field")
    return cats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xlsx", default=DEFAULT_XLSX)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--symlink", action="store_true", help="symlink instead of copying images")
    args = parser.parse_args()

    df = pd.read_excel(args.xlsx)
    df["categories"] = df["image_caption"].fillna("").astype(str).apply(categorize)
    # the same image can occur in several rows (with different captions): combine their categories
    per_image = df.groupby("image_path")["categories"].agg(lambda s: sorted(set().union(*s)))

    out_root = Path(args.out)
    counts, missing, n_multi = {}, [], 0
    for image_path, cats in per_image.items():
        if len(cats) != 1:
            n_multi += len(cats) > 1
            continue
        cat = cats[0]
        src = Path(image_path)
        if not src.exists():
            missing.append(str(src))
            continue
        dst_dir = out_root / cat
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{src.parent.name}__{src.name}"
        if not dst.exists():
            if args.symlink:
                dst.symlink_to(src)
            else:
                shutil.copy2(src, dst)
        counts[cat] = counts.get(cat, 0) + 1

    print(f"Rows considered: {len(df)}")
    for cat, n in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"{cat:15s} {n}")
    print(f"Skipped (more than one category): {n_multi}")
    if missing:
        print(f"WARNING: {len(missing)} image files not found, e.g. {missing[:3]}")
    print(f"Output written to {out_root.resolve()}")


if __name__ == "__main__":
    main()
