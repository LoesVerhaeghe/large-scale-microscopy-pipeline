#!/usr/bin/env python3
"""
Grouped train/validation/test split for floc sizes (phase contrast, 100 um).

    test        = all eligible images since April 2026 (unchanged temporal hold-out)
    train + val = all eligible images before April 2026
    validation  = split_common.VAL_FRACTION of those experiments (order_nr),
                  stratified on the dominant floc-size class of the experiment

Targets: the four floc-size percentages (must be present and sum to 100);
target_* columns hold the same values as fractions (0-1).

Output: outputs/data_exploration/train_val_test_splits/flocsizes_train_val_test_split.xlsx
        sheets: train, validation, test

Run from anywhere:
    python data_exploration/train_val_test_split_newdata_test/train_val_test_split_flocsize.py
"""

import numpy as np

from split_common import (OUTPUT_DIR, RANDOM_SEED, VAL_FRACTION, finalize, load_phase_contrast,
                          strata_from_dominant_class)

LABEL_COLUMNS = [
    "Klein (KLEI_VGR_3) [%]",
    "Middelgroot (MIDG_VGR_3) [%]",
    "Groot (GROO_VGR_3) [%]",
    "Gedispergeerd (GEDI_VGR_3) [%]",
]
TARGET_COLUMNS = {col: f"target_{col}" for col in LABEL_COLUMNS}
OUTPUT_FILE = OUTPUT_DIR / "flocsizes_train_val_test_split.xlsx"

OUTPUT_COLUMNS = [
    "experiment_id",
    "images_in_experiment",
    "image_index_within_experiment",
    "resolved_image_path",
    "image_path",
    "sample_barcode",
    "order_nr",
    "installatie_naam",
    "datum_monstername",
] + LABEL_COLUMNS


def prepare(df, name):
    df = df.drop_duplicates(subset=["image_path"])
    valid = df[LABEL_COLUMNS].notna().all(axis=1)
    valid &= np.isclose(df[LABEL_COLUMNS].sum(axis=1), 100, atol=0.01)
    print(f"{name}: removed {(~valid).sum():,} images with missing/invalid floc-size labels")
    out = df.loc[valid, OUTPUT_COLUMNS].copy()
    for col, target_col in TARGET_COLUMNS.items():
        out[target_col] = out[col] / 100    # original % column is kept as is
    return out.reset_index(drop=True)


if __name__ == "__main__":
    before, since = load_phase_contrast(label_columns=LABEL_COLUMNS)
    train_full = prepare(before, "before april 2026")
    test = prepare(since, "since april 2026")
    finalize(train_full, test, strata_from_dominant_class(train_full, LABEL_COLUMNS), OUTPUT_FILE,
             VAL_FRACTION, RANDOM_SEED, continuous_columns=LABEL_COLUMNS)
