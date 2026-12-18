#!/usr/bin/env python3
"""
Create the floc-size train/test split for DARK FIELD microscopy images.

Same set-up as train_test_split_flocsize.py (phase contrast), but the images
are selected with the DarkField classifier instead of the PhaseContrast one.

Input 1 (DarkField classifier output, with OCR scale-bar columns):
    data/DarkField classifier/microscopyClassificationsV2_OCR_clean.csv              -> train
    data/DarkField classifier/microscopyClassifications_since_april2026_OCR_clean.csv -> test

    Eligible images:
        classification_category == "Dark Field"
        ocr_text_clean          in SCALE_BARS  (dark-field images are mostly "200 um")
        confidence              >= MIN_CONFIDENCE

Input 2 (labels / metadata):
    data/microscopic_match_table_extended.xlsx                 -> train
    data/microscopic_match_table_extended_since_april2026.xlsx -> test

    Matched on image_path; experiments are grouped by order_nr.

Split:
    train = all eligible data before April 2026
    test  = all eligible data since April 2026 (temporal hold-out)
    No order_nr may occur in both sheets.

Output:
    data/analysis/train_test_splits_newdata_test/flocsizes_darkfield_train_test_split.xlsx
    Sheets: train, test (same columns as flocsizes_train_test_split.xlsx)

Run from anywhere:
    python data_exploration/train_test_split_newdata_test/train_test_split_flocsize_darkfield.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# ADAPTABLE SETTINGS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data"

TRAIN_CSV = DATA / "DarkField classifier" / "microscopyClassificationsV2_OCR_clean.csv"
TEST_CSV = DATA / "DarkField classifier" / "microscopyClassifications_since_april2026_OCR_clean.csv"

TRAIN_EXCEL = DATA / "microscopic_match_table_extended.xlsx"
TEST_EXCEL = DATA / "microscopic_match_table_extended_since_april2026.xlsx"

OUTPUT_FILE = DATA / "analysis" / "train_test_splits_newdata_test" / "flocsizes_darkfield_train_test_split.xlsx"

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


# =============================================================================
# HELPERS
# =============================================================================

def normalize_path(path):
    """Normalize image paths so CSV and Excel paths can be matched."""
    if pd.isna(path):
        return None
    path = str(path).strip().replace("\\", "/")
    while "//" in path:
        path = path.replace("//", "/")
    return path.lower()


def check_columns(df, columns, name):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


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
    """Attach the match-table metadata and labels to the eligible images."""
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


def summarize(name, df):
    print(f"\n{name}: {len(df):,} images, {df['order_nr'].nunique():,} experiments")
    dates = pd.to_datetime(df["datum_monstername"], errors="coerce")
    print(f"  sampling dates: {dates.min()} -> {dates.max()}")
    print(df[LABEL_COLUMNS].agg(["mean", "std", "min", "median", "max"]).round(2).to_string())


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; use --overwrite to replace it")

    csv_columns = ["image_path", "classification_category", "resolved_image_path",
                   "confidence", "status", "ocr_text_clean"]
    excel_columns = ["image_path", "order_nr", "sample_barcode", "installatie_naam",
                     "datum_monstername"] + LABEL_COLUMNS

    splits = {}
    for name, csv_file, excel_file in [("train", TRAIN_CSV, TRAIN_EXCEL), ("test", TEST_CSV, TEST_EXCEL)]:
        print(f"\n--- {name} ---")
        classifications = pd.read_csv(csv_file)
        excel = pd.read_excel(excel_file)
        check_columns(classifications, csv_columns, csv_file.name)
        check_columns(excel, excel_columns, excel_file.name)

        eligible = filter_eligible(classifications, name)
        matched = match_dataset(eligible, excel, name)
        splits[name] = make_output(clean_labels(matched, name))

    train, test = splits["train"], splits["test"]

    # Group leakage checks
    for column in ["order_nr", "sample_barcode", "resolved_image_path"]:
        overlap = set(train[column].dropna().astype(str)) & set(test[column].dropna().astype(str))
        if overlap:
            raise ValueError(f"{len(overlap)} {column} values occur in both train and test, e.g. {sorted(overlap)[:5]}")
    print("\nTrain/test separation verified (order_nr, sample_barcode, image path).")

    summarize("TRAIN (before April 2026)", train)
    summarize("TEST (since April 2026)", test)
    total = len(train) + len(test)
    print(f"\nTest fraction: {len(test) / total * 100:.1f}% of images, "
          f"{test['order_nr'].nunique() / (train['order_nr'].nunique() + test['order_nr'].nunique()) * 100:.1f}% of experiments")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        train.to_excel(writer, sheet_name="train", index=False)
        test.to_excel(writer, sheet_name="test", index=False)
    print(f"\nWritten: {args.output}")


if __name__ == "__main__":
    main()
