#!/usr/bin/env python3
"""
Grouped train/validation/test split for floc sizes on DARK FIELD images.

Same set-up as train_val_test_split_flocsize.py (phase contrast), but images are
selected with the DarkField classifier:
    classification_category == "Dark Field", status == "ok",
    ocr_text_clean in SCALE_BARS, confidence >= MIN_CONFIDENCE

    test        = all eligible images since April 2026 (unchanged temporal hold-out)
    train + val = all eligible images before April 2026
    validation  = split_common.VAL_FRACTION of those experiments (order_nr),
                  stratified on the dominant floc-size class of the experiment

Output: outputs/data_exploration/train_val_test_splits/flocsizes_darkfield_train_val_test_split.xlsx
        sheets: train, validation, test (same columns as the phase-contrast file)

Run from anywhere:
    python data_exploration/train_val_test_split_newdata_test/train_val_test_split_flocsize_darkfield.py
"""

import numpy as np
import pandas as pd

from split_common import (DATA, OUTPUT_DIR, RANDOM_SEED, TEST_EXCEL, TRAIN_EXCEL, VAL_FRACTION,
                          check_columns, finalize, normalize_path, strata_from_dominant_class)

TRAIN_CSV = DATA / "DarkField classifier" / "microscopyClassificationsV2_OCR_clean.csv"
TEST_CSV = DATA / "DarkField classifier" / "microscopyClassifications_since_april2026_OCR_clean.csv"
OUTPUT_FILE = OUTPUT_DIR / "flocsizes_darkfield_train_val_test_split.xlsx"

CATEGORY = "Dark Field"
SCALE_BARS = {"200 um"}      # set to None to keep every magnification
MIN_CONFIDENCE = 0.0         # e.g. 0.9 to drop uncertain classifier predictions

LABEL_COLUMNS = [
    "Klein (KLEI_VGR_3) [%]",
    "Middelgroot (MIDG_VGR_3) [%]",
    "Groot (GROO_VGR_3) [%]",
    "Gedispergeerd (GEDI_VGR_3) [%]",
]
TARGET_COLUMNS = {col: f"target_{col}" for col in LABEL_COLUMNS}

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


def filter_eligible(df, name):
    keep = df["classification_category"].astype(str).str.strip() == CATEGORY
    keep &= df["status"].astype(str).str.strip() == "ok"
    if SCALE_BARS is not None:
        keep &= df["ocr_text_clean"].astype(str).str.strip().str.lower().isin(SCALE_BARS)
    keep &= pd.to_numeric(df["confidence"], errors="coerce") >= MIN_CONFIDENCE
    eligible = df[keep].drop_duplicates("image_path").copy()
    print(f"{name}: {len(df):,} classified images, {len(eligible):,} eligible")
    return eligible


def match_dataset(eligible, df_excel, name):
    eligible = eligible.copy()
    df_excel = df_excel.copy()
    eligible["_match_path"] = eligible["image_path"].apply(normalize_path)
    df_excel["_match_path"] = df_excel["image_path"].apply(normalize_path)
    lookup = df_excel.drop_duplicates("_match_path").set_index("_match_path")
    matched = eligible[eligible["_match_path"].isin(lookup.index)]
    print(f"{name}: matched {len(matched):,}, unmatched {len(eligible) - len(matched):,}")
    result = lookup.loc[matched["_match_path"]].reset_index(drop=True)
    result["resolved_image_path"] = matched["resolved_image_path"].values
    return result


def clean_labels(df, name):
    """Keep images with all four floc-size percentages present and summing to 100."""
    df = df.drop_duplicates(subset=["image_path"])
    valid = df[LABEL_COLUMNS].notna().all(axis=1)
    valid &= np.isclose(df[LABEL_COLUMNS].sum(axis=1), 100, atol=0.01)
    print(f"{name}: removed {(~valid).sum():,} images with missing/invalid floc-size labels")
    df = df.loc[valid].copy()
    if df["order_nr"].isna().any():
        raise ValueError(f"{name}: matched images with missing order_nr")
    conflicting = df.groupby("order_nr")[LABEL_COLUMNS].nunique().gt(1).any(axis=1)
    if conflicting.any():
        raise ValueError(f"{name}: conflicting labels within order_nr {list(conflicting[conflicting].index[:5])}")
    return df


def make_output(df):
    df = df.sort_values(["order_nr", "image_path"]).copy()
    # experiment = order_nr; recomputed after filtering so counts are correct
    df["experiment_id"] = df["order_nr"].astype(str)
    df["images_in_experiment"] = df.groupby("order_nr")["image_path"].transform("count")
    df["image_index_within_experiment"] = df.groupby("order_nr").cumcount() + 1
    out = df[OUTPUT_COLUMNS].copy()
    for col, target_col in TARGET_COLUMNS.items():
        out[target_col] = out[col] / 100  # original % columns are kept as is
    return out.reset_index(drop=True)


if __name__ == "__main__":
    csv_columns = ["image_path", "classification_category", "resolved_image_path",
                   "confidence", "status", "ocr_text_clean"]
    excel_columns = ["image_path", "order_nr", "sample_barcode", "installatie_naam",
                     "datum_monstername"] + LABEL_COLUMNS

    tables = {}
    for name, csv_file, excel_file in [("before april 2026", TRAIN_CSV, TRAIN_EXCEL),
                                       ("since april 2026", TEST_CSV, TEST_EXCEL)]:
        print(f"\n--- {name} ---")
        classifications = pd.read_csv(csv_file)
        excel = pd.read_excel(excel_file)
        check_columns(classifications, csv_columns, csv_file.name)
        check_columns(excel, excel_columns, excel_file.name)
        matched = match_dataset(filter_eligible(classifications, name), excel, name)
        tables[name] = make_output(clean_labels(matched, name))

    train_full, test = tables["before april 2026"], tables["since april 2026"]
    finalize(train_full, test, strata_from_dominant_class(train_full, LABEL_COLUMNS), OUTPUT_FILE,
             VAL_FRACTION, RANDOM_SEED, continuous_columns=LABEL_COLUMNS)
