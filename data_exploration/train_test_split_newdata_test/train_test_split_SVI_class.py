#!/usr/bin/env python3

"""
Convert the continuous SVI train/test split into SVI classes.

Input:
    SVI_train_test_split.xlsx
    (output of train_test_split_SVI.py, sheets "train" and "test")

Classes:
    low    : SVI < 70
    normal : 70 <= SVI <= 150
    high   : SVI > 150

Output:
    SVI_class_train_test_split.xlsx

    Sheets:
        train
        test

    Same columns as the input, plus SVI_class and label_id
    (low = 0, normal = 1, high = 2).
"""

import pandas as pd


# =============================================================================
# SETTINGS
# =============================================================================

INPUT_FILE = "data/analysis/train_test_splits_newdata_test/SVI_train_test_split.xlsx"
OUTPUT_FILE = "data/analysis/train_test_splits_newdata_test/SVI_class_train_test_split.xlsx"

SVI_COLUMN = "SVI"
CLASS_COLUMN = "label"

LOW_THRESHOLD = 70    # SVI <  70        -> low
HIGH_THRESHOLD = 150  # SVI >  150       -> high
                      # 70 <= SVI <= 150 -> normal

LABEL_ID_COLUMN = "label_id"

CLASS_ORDER = ["low", "normal", "high"]
CLASS_TO_ID = {cls: i for i, cls in enumerate(CLASS_ORDER)}  # low=0, normal=1, high=2


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def svi_to_class(svi):
    if pd.isna(svi):
        return None
    if svi < LOW_THRESHOLD:
        return "low"
    if svi > HIGH_THRESHOLD:
        return "high"
    return "normal"


def add_class_labels(df, split_name):
    df = df.copy()

    if SVI_COLUMN not in df.columns:
        raise ValueError(f'Column "{SVI_COLUMN}" missing from sheet "{split_name}"')

    df[SVI_COLUMN] = pd.to_numeric(df[SVI_COLUMN], errors="coerce")

    n_missing = df[SVI_COLUMN].isna().sum()
    if n_missing:
        print(f"{split_name}: dropping {n_missing:,} rows with missing/non-numeric SVI")
        df = df[df[SVI_COLUMN].notna()].copy()

    df[CLASS_COLUMN] = df[SVI_COLUMN].apply(svi_to_class)
    df[LABEL_ID_COLUMN] = df[CLASS_COLUMN].map(CLASS_TO_ID).astype(int)

    # Place the class and label_id columns right after SVI
    cols = list(df.columns)
    cols.remove(CLASS_COLUMN)
    cols.remove(LABEL_ID_COLUMN)
    svi_idx = cols.index(SVI_COLUMN)
    cols.insert(svi_idx + 1, CLASS_COLUMN)
    cols.insert(svi_idx + 2, LABEL_ID_COLUMN)

    return df[cols].reset_index(drop=True)


def print_class_summary(df, split_name):
    print(f"\n{split_name} ({len(df):,} images, {df['order_nr'].nunique():,} groups)")

    image_counts = df[CLASS_COLUMN].value_counts().reindex(CLASS_ORDER, fill_value=0)
    group_counts = (
        df.drop_duplicates("order_nr")[CLASS_COLUMN]
        .value_counts()
        .reindex(CLASS_ORDER, fill_value=0)
    )

    for cls in CLASS_ORDER:
        n_img = image_counts[cls]
        pct = n_img / len(df) * 100 if len(df) else 0
        print(f"  {cls:<7}: {n_img:>6,} images ({pct:5.1f}%), {group_counts[cls]:>5,} groups")


# =============================================================================
# READ DATA
# =============================================================================

print("Reading input:")
print(INPUT_FILE)

train = pd.read_excel(INPUT_FILE, sheet_name="train")
test = pd.read_excel(INPUT_FILE, sheet_name="test")


# =============================================================================
# ADD CLASS LABELS
# =============================================================================

train = add_class_labels(train, "train")
test = add_class_labels(test, "test")


# =============================================================================
# PRINT SUMMARY
# =============================================================================

print("\n" + "=" * 60)
print("SVI CLASS DISTRIBUTION")
print(f"low < {LOW_THRESHOLD} <= normal <= {HIGH_THRESHOLD} < high")
print(f"label_id mapping: {CLASS_TO_ID}")
print("=" * 60)

print_class_summary(train, "Train")
print_class_summary(test, "Test")


# =============================================================================
# WRITE EXCEL
# =============================================================================

print("\nWriting output to:")
print(OUTPUT_FILE)

with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    train.to_excel(writer, sheet_name="train", index=False)
    test.to_excel(writer, sheet_name="test", index=False)

print("\nDone.")
