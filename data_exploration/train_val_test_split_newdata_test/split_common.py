"""
Shared helpers for the train/validation/test split scripts in this folder.

Set-up (identical for every task):
    test        = all eligible data since April 2026   (temporal hold-out, unchanged
                  w.r.t. data_exploration/train_test_split_newdata_test)
    train + val = all eligible data before April 2026  (= the old "train" sheet)
    validation  = VAL_FRACTION of the old train experiments (order_nr), drawn at
                  random but stratified on the target, so the class balance of the
                  validation sheet matches train.

Every order_nr (and therefore every sample_barcode / image) is in exactly one sheet.
The validation sheet is meant for model selection (best epoch, hyper-parameters,
thresholds); the test sheet must only be used for the final evaluation.

Output workbooks have three sheets: "train", "validation", "test".
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# =============================================================================
# SETTINGS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "data_exploration" / "train_val_test_splits"

PC_TRAIN_CSV = DATA / "PhaseContrast Classifier" / "microscopyClassificationsV2_OCR_clean.csv"
PC_TEST_CSV = DATA / "PhaseContrast Classifier" / "microscopyClassifications_since_april2026_OCR_clean.csv"

TRAIN_EXCEL = DATA / "microscopic_match_table_extended.xlsx"
TEST_EXCEL = DATA / "microscopic_match_table_extended_since_april2026.xlsx"

VAL_FRACTION = 0.15   # fraction of the pre-April-2026 experiments (order_nr) used for validation
RANDOM_SEED = 0

SHEETS = ("train", "validation", "test")
LEAKAGE_COLUMNS = ("order_nr", "sample_barcode", "resolved_image_path")


# =============================================================================
# READING AND MATCHING (phase-contrast pipeline, same logic as the original scripts)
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


def filter_eligible_phase_contrast(df):
    """Phase-contrast images with a 100 um scale bar."""
    return df[
        (df["classification_category"].astype(str).str.strip() == "Phase Contrast")
        & (df["ocr_text_clean"].astype(str).str.strip().str.lower() == "100 um")
    ].copy()


def match_dataset(eligible, df_excel, name):
    """Attach match-table metadata and labels to the eligible images."""
    eligible = eligible.copy()
    df_excel = df_excel.copy()
    eligible["_match_path"] = eligible["image_path"].apply(normalize_path)
    df_excel["_match_path"] = df_excel["image_path"].apply(normalize_path)

    lookup = df_excel.drop_duplicates("_match_path").set_index("_match_path")
    in_lookup = eligible["_match_path"].isin(lookup.index)
    matched = eligible[in_lookup]
    print(f"{name}: matched {len(matched):,}, unmatched {(~in_lookup).sum():,}")

    result = lookup.loc[matched["_match_path"]].reset_index(drop=True)
    result["resolved_image_path"] = matched["resolved_image_path"].values

    if "experiment_id" not in result.columns:
        result["experiment_id"] = result["order_nr"]
    if "images_in_experiment" not in result.columns:
        result["images_in_experiment"] = result.groupby("order_nr")["image_path"].transform("count")
    if "image_index_within_experiment" not in result.columns:
        result["image_index_within_experiment"] = result.groupby("order_nr").cumcount() + 1
    return result


def load_phase_contrast(train_excel=TRAIN_EXCEL, test_excel=TEST_EXCEL, label_columns=()):
    """Return the matched (not yet label-filtered) pre- and post-April-2026 tables."""
    matched = {}
    for name, csv_file, excel_file in [("before april 2026", PC_TRAIN_CSV, train_excel),
                                       ("since april 2026", PC_TEST_CSV, test_excel)]:
        print(f"\nReading {name}: {csv_file.name} + {excel_file.name}")
        csv = pd.read_csv(csv_file)
        excel = pd.read_excel(excel_file)
        check_columns(csv, ["image_path", "classification_category", "ocr_text_clean",
                            "resolved_image_path"], csv_file.name)
        check_columns(excel, ["image_path", "order_nr", *label_columns], excel_file.name)
        eligible = filter_eligible_phase_contrast(csv)
        print(f"{name}: {len(eligible):,} eligible images")
        matched[name] = match_dataset(eligible, excel, name)
    return matched["before april 2026"], matched["since april 2026"]


# =============================================================================
# STRATIFICATION KEYS (one value per order_nr)
# =============================================================================

def strata_from_label(df, column="label"):
    """Classification: the (majority) label of each experiment."""
    return df.groupby("order_nr")[column].agg(lambda s: s.mode().iloc[0]).astype(str)


def strata_from_dominant_class(df, columns):
    """Compositional targets (floc sizes): the class with the largest mean share."""
    return df.groupby("order_nr")[list(columns)].mean().idxmax(axis=1).astype(str)


def strata_from_quantiles(df, column, n_bins=5):
    """Continuous targets (SVI): quantile bin of the experiment mean."""
    values = pd.to_numeric(df[column], errors="coerce").groupby(df["order_nr"]).mean()
    return pd.qcut(values, q=n_bins, labels=False, duplicates="drop").astype(str)


# =============================================================================
# VALIDATION SPLIT
# =============================================================================

def split_off_validation(train_full, strata, val_fraction=VAL_FRACTION, seed=RANDOM_SEED):
    """
    Move `val_fraction` of the experiments (order_nr) of `train_full` to a
    validation set, stratified on `strata` (Series indexed by order_nr).
    Strata with fewer than 2 experiments are merged into the next-smallest stratum
    so stratification is possible.
    """
    strata = strata.loc[sorted(train_full["order_nr"].unique())].astype(str)
    counts = strata.value_counts()
    while len(counts) > 1 and counts.min() < 2:
        smallest, next_smallest = counts.sort_values(kind="stable").index[:2]
        print(f"Merging stratum '{smallest}' ({counts[smallest]} experiment(s)) into "
              f"'{next_smallest}' for stratification")
        strata = strata.replace(smallest, next_smallest)
        counts = strata.value_counts()

    fit_ids, val_ids = train_test_split(
        strata.index.to_numpy(),
        test_size=val_fraction,
        random_state=seed,
        stratify=strata.to_numpy(),
    )
    val_ids = set(val_ids)
    is_val = train_full["order_nr"].isin(val_ids)
    train = train_full.loc[~is_val].reset_index(drop=True)
    validation = train_full.loc[is_val].reset_index(drop=True)
    return train, validation


# =============================================================================
# CHECKS, SUMMARY, OUTPUT
# =============================================================================

def check_isolation(splits):
    """No experiment, sample or image may occur in two sheets."""
    names = list(splits)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            for column in LEAKAGE_COLUMNS:
                if column not in splits[left] or column not in splits[right]:
                    continue
                overlap = (set(splits[left][column].dropna().astype(str))
                           & set(splits[right][column].dropna().astype(str)))
                if overlap:
                    raise ValueError(f"{len(overlap)} {column} values occur in both {left} and "
                                     f"{right}, e.g. {sorted(overlap)[:5]}")
    for name, df in splits.items():
        if df["order_nr"].isna().any():
            raise ValueError(f"{name}: images with missing order_nr")
    print("\nSeparation verified (order_nr, sample_barcode, resolved_image_path) across "
          + " / ".join(names) + ".")


def summarize_sizes(splits):
    total_images = sum(len(df) for df in splits.values())
    total_groups = sum(df["order_nr"].nunique() for df in splits.values())
    print("\n" + "=" * 60 + "\nFINAL SPLIT\n" + "=" * 60)
    for name, df in splits.items():
        n_groups = df["order_nr"].nunique()
        dates = pd.to_datetime(df["datum_monstername"], errors="coerce")
        print(f"{name:<11}: {len(df):>6,} images ({len(df) / total_images * 100:5.1f}%), "
              f"{n_groups:>5,} experiments ({n_groups / total_groups * 100:5.1f}%), "
              f"dates {dates.min():%Y-%m-%d} -> {dates.max():%Y-%m-%d}")


def summarize_classes(splits, column="label"):
    """Experiments (order_nr) per class in every sheet."""
    print("\nExperiments per class:")
    table = pd.DataFrame({
        name: df.groupby("order_nr")[column].first().value_counts()
        for name, df in splits.items()
    }).fillna(0).astype(int)
    pct = table.div(table.sum()).mul(100).round(1).add_suffix(" (%)")
    print(table.join(pct).to_string())
    for name, df in splits.items():
        missing = set(table.index) - set(df[column].astype(str).unique())
        if missing:
            print(f"WARNING: {name} has no experiments of class {sorted(missing)}")


def summarize_continuous(splits, columns):
    for name, df in splits.items():
        print(f"\n{name} (per image):")
        print(df[list(columns)].apply(pd.to_numeric, errors="coerce")
              .agg(["mean", "std", "min", "median", "max"]).round(2).to_string())


def write_workbook(splits, output_file):
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        for name in SHEETS:
            splits[name].to_excel(writer, sheet_name=name, index=False)
    print(f"\nWritten: {output_file}")


def sort_split(df):
    return df.sort_values(["order_nr", "image_index_within_experiment"]).reset_index(drop=True)


def finalize(train_full, test, strata, output_file, val_fraction=VAL_FRACTION, seed=RANDOM_SEED,
             label_column=None, continuous_columns=None):
    """Split off validation, check, summarize and write the three-sheet workbook."""
    train, validation = split_off_validation(train_full, strata, val_fraction, seed)
    splits = {"train": sort_split(train), "validation": sort_split(validation), "test": sort_split(test)}
    check_isolation(splits)
    summarize_sizes(splits)
    if label_column is not None:
        summarize_classes(splits, label_column)
    if continuous_columns is not None:
        summarize_continuous(splits, continuous_columns)
    write_workbook(splits, output_file)
    return splits


# =============================================================================
# CLASSIFICATION TASKS (filament abundance, filament effect, floc structure)
# =============================================================================

CLASSIFICATION_OUTPUT_COLUMNS = [
    "experiment_id",
    "label",
    "label_id",
    "images_in_experiment",
    "image_index_within_experiment",
    "resolved_image_path",
    "image_path",
    "sample_barcode",
    "order_nr",
    "labo_nummer",
    "installatie_naam",
    "datum_monstername",
]


def build_classification_split(label_column, label_mapping, output_file,
                               val_fraction=VAL_FRACTION, seed=RANDOM_SEED):
    """Phase-contrast classification split; labels outside `label_mapping` are dropped."""
    before, since = load_phase_contrast(label_columns=[label_column])
    valid = {label.strip().casefold() for label in label_mapping}

    def prepare(df, name):
        labels = df[label_column].astype("string").str.strip().str.casefold()
        df = df.loc[labels.isin(valid)].drop_duplicates(subset=["image_path"]).copy()
        print(f"{name}: {len(df):,} images with a valid label")
        df["label"] = df[label_column].astype("string")
        df["label_id"] = df["label"].map(label_mapping)
        for col in CLASSIFICATION_OUTPUT_COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        return df[CLASSIFICATION_OUTPUT_COLUMNS].reset_index(drop=True)

    train_full = prepare(before, "before april 2026")
    test = prepare(since, "since april 2026")
    return finalize(train_full, test, strata_from_label(train_full), output_file,
                    val_fraction, seed, label_column="label")
