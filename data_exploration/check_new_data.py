import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import math

# Paths
csv_file = "data/analysis/train_test_splits_newdata_test/filamentabundance_train_test_split_majority.xlsx"
image_column = "image_path" 
output_dir = Path("outputs/data_exploration/new_data/zeer_veel_images")

output_dir.mkdir(parents=True, exist_ok=True)

# Read CSV
df = pd.read_excel(csv_file, sheet_name='test')

# Keep only rows where label == 'Zeer veel'
df = df[df["label"] == "Zeer veel"].copy()

# Group images by order_nr
for order_nr, group in df.groupby("order_nr", dropna=False):

    image_paths = group[image_column].dropna().tolist()

    if not image_paths:
        continue

    n_images = len(image_paths)
    n_cols = min(4, n_images)
    n_rows = math.ceil(n_images / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4 * n_cols, 4 * n_rows),
        squeeze=False
    )

    fig.suptitle(
        f"Order nr: {order_nr} ({n_images} images)",
        fontsize=14
    )

    for ax, image_path in zip(axes.flat, image_paths):
        try:
            image = Image.open(image_path)
            ax.imshow(image)
            ax.set_title(Path(image_path).name, fontsize=8)
            ax.axis("off")
        except Exception as e:
            ax.set_title(f"Could not load image\n{Path(image_path).name}")
            ax.axis("off")
            print(f"Error loading {image_path}: {e}")

    # Hide unused subplots
    for ax in axes.flat[n_images:]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(
        output_dir / f"order_{order_nr}_zeer_veel.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)

print(f"Done. Figures saved to: {output_dir}")
