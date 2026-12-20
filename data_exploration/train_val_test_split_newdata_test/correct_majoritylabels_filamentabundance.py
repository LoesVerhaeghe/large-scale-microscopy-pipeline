#!/usr/bin/env python3
"""
Replace the filament-abundance labels by the majority labels, in all three sheets
(train, validation, test) of the train/validation/test split.

Run after train_val_test_split_filamentabundance.py:
    python data_exploration/train_val_test_split_newdata_test/correct_majoritylabels_filamentabundance.py
"""

import pandas as pd

from split_common import DATA, OUTPUT_DIR, SHEETS

ORIGINAL_FILE = OUTPUT_DIR / "filamentabundance_train_val_test_split.xlsx"
MAJORITY_LABELS_FILE = DATA / "analysis" / "filaments" / "SSCO_FIG_2_GroupSplit_Seed0_Majority.xlsx"
NEW_FILE = OUTPUT_DIR / "filamentabundance_train_val_test_split_majority.xlsx"

ID_COL = "resolved_image_path"


if __name__ == "__main__":
    # The majority-label file has its own (older) train/test sheets: combine them
    majority_df = pd.concat(
        [pd.read_excel(MAJORITY_LABELS_FILE, sheet_name=sheet) for sheet in ("train", "test")],
        ignore_index=True,
    )
    if majority_df[ID_COL].duplicated().any():
        raise ValueError("Duplicate image identifiers found across majority train and test.")
    majority_map = majority_df.set_index(ID_COL)

    total_changed = 0
    with pd.ExcelWriter(NEW_FILE, engine="openpyxl") as writer:
        for sheet in SHEETS:
            df = pd.read_excel(ORIGINAL_FILE, sheet_name=sheet)

            matched = df[ID_COL].isin(majority_map.index)
            new_labels = df[ID_COL].map(majority_map["label"])
            new_label_ids = df[ID_COL].map(majority_map["label_id"])

            # Compare labels ignoring capitalization and surrounding spaces
            original_norm = df["label"].fillna("").astype(str).str.strip().str.lower()
            majority_norm = new_labels.fillna("").astype(str).str.strip().str.lower()
            changed = matched & new_labels.notna() & original_norm.ne(majority_norm)

            df.loc[changed, "label"] = new_labels[changed]
            df.loc[changed, "label_id"] = new_label_ids[changed]
            df.to_excel(writer, sheet_name=sheet, index=False)

            n_changed = int(changed.sum())
            total_changed += n_changed
            print(f"\n{sheet}:")
            print(f"  Rows: {len(df)}")
            print(f"  Matched images: {int(matched.sum())}")
            print(f"  Unmatched images: {int((~matched).sum())}")
            print(f"  Labels changed: {n_changed}")

    print(f"\nTotal labels changed: {total_changed}")
    print(f"Saved to: {NEW_FILE}")
