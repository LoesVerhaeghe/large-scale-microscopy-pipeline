#!/usr/bin/env python3
"""
Grouped train/validation/test split for floc structure (phase contrast, 100 um).

    test        = all eligible images since April 2026 (unchanged temporal hold-out)
    train + val = all eligible images before April 2026
    validation  = split_common.VAL_FRACTION of those experiments (order_nr),
                  stratified on the experiment label

Label column: Structuur (STRU_VMF_2)

Output: outputs/data_exploration/train_val_test_splits/flocstructure_train_val_test_split.xlsx
        sheets: train, validation, test

Run from anywhere:
    python data_exploration/train_val_test_split_newdata_test/train_val_test_split_flocstructure.py
"""

from split_common import OUTPUT_DIR, RANDOM_SEED, VAL_FRACTION, build_classification_split

LABEL_COLUMN = "Structuur (STRU_VMF_2)"
LABEL_MAPPING = {
    "Diffuus": 0,
    "Compact": 1,
}
OUTPUT_FILE = OUTPUT_DIR / "flocstructure_train_val_test_split.xlsx"


if __name__ == "__main__":
    build_classification_split(LABEL_COLUMN, LABEL_MAPPING, OUTPUT_FILE, VAL_FRACTION, RANDOM_SEED)
