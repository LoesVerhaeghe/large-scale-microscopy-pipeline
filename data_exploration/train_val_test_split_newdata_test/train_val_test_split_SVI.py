#!/usr/bin/env python3
"""
Grouped train/validation/test split for SVI regression (phase contrast, 100 um).

    test        = all eligible images since April 2026 (unchanged temporal hold-out)
    train + val = all eligible images before April 2026
    validation  = split_common.VAL_FRACTION of those experiments (order_nr),
                  stratified on SVI quintiles of the experiment

SVI comes from the *_withsvi match tables; images without SVI or with SVI >= 500
are removed.

Output: outputs/data_exploration/train_val_test_splits/SVI_train_val_test_split.xlsx
        sheets: train, validation, test

Run from anywhere:
    python data_exploration/train_val_test_split_newdata_test/train_val_test_split_SVI.py
"""

import pandas as pd

from split_common import (DATA, OUTPUT_DIR, RANDOM_SEED, VAL_FRACTION, finalize, load_phase_contrast,
                          strata_from_quantiles)

TRAIN_EXCEL = DATA / "microscopic_match_table_extended_withsvi.xlsx"
TEST_EXCEL = DATA / "microscopic_match_table_extended_since_april2026_withsvi.xlsx"
LABEL_COLUMN = "SVI"
MAX_SVI = 500
N_STRATA = 5
OUTPUT_FILE = OUTPUT_DIR / "SVI_train_val_test_split.xlsx"

OUTPUT_COLUMNS = [
    "experiment_id",
    "SVI",
    "images_in_experiment",
    "image_index_within_experiment",
    "resolved_image_path",
    "image_path",
    "sample_barcode",
    "order_nr",
    "installatie_naam",
    "datum_monstername",
]


def prepare(df, name):
    df = df.drop_duplicates(subset=["image_path"]).copy()
    df["SVI"] = pd.to_numeric(df[LABEL_COLUMN], errors="coerce")
    df = df[df["SVI"].notna() & (df["SVI"] < MAX_SVI)]
    print(f"{name}: {len(df):,} images remaining after removing missing SVI and SVI >= {MAX_SVI}")
    return df[OUTPUT_COLUMNS].reset_index(drop=True)


if __name__ == "__main__":
    before, since = load_phase_contrast(TRAIN_EXCEL, TEST_EXCEL, label_columns=[LABEL_COLUMN])
    train_full = prepare(before, "before april 2026")
    test = prepare(since, "since april 2026")
    finalize(train_full, test, strata_from_quantiles(train_full, "SVI", N_STRATA), OUTPUT_FILE,
             VAL_FRACTION, RANDOM_SEED, continuous_columns=["SVI"])
