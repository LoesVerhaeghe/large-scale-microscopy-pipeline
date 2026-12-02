"""
Dataset overview: count how much data we have.

This script does NOT create new matches or run any model. It only reads the
existing Excel overviews, the image folders on disk, and the match tables /
classifier outputs that were already produced by:
    - match_recent_experiment.py  (+ the older version for the historical data)
    - check_matches.py
    - PhaseContrast Classifier/classifyMicroscopyPhase.py (+ OCR cleaning)

It reports:
    1. Number of inspections (rows in the "Overzicht" sheets of both overview Excel files)
    2. Number of images on disk, and microscopic vs non-microscopic images
    3. How many inspections can be linked to images, and for how many images we
       have additional information (advice text, SVI, lab results, Access problems)

A summary is written to outputs/data_exploration/dataset_overview_counts.xlsx
"""

import os
from pathlib import Path
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Paths (same files as used in the other data_exploration scripts)
# ----------------------------------------------------------------------------
ORIGINAL_DIR = Path("data/Aquafin data (vertrouwelijk NDA)-ORIGINAL")
EXCEL_NEW = ORIGINAL_DIR / "microscopie_compleet_overzicht aanvulling tot september 2026.xlsx"
EXCEL_OLD = ORIGINAL_DIR / "microscopie_compleet_overzicht (slims databank + oude access databank).xlsx"

IMAGE_FOLDERS = {
    "historische foto's": ORIGINAL_DIR / "microscopie historische foto's (en aanverwante documenten)",
    "historische foto's cleaned": Path("data/Aquafin_data_cleaned/microscopie historische foto's (en aanverwante documenten)"),
    "recente foto's (UGent)": ORIGINAL_DIR / "microscopie recente foto's (uitgebreider ifv Ugent)",
    "data since April 2026": ORIGINAL_DIR / "data_since_April2026",
    "extracted from pdf/docx": Path("data/Aquafin_data_cleaned/extracted_images"),
}

# match outputs (old/historical data = first matching round, new = since April 2026)
ALL_MATCHES_OLD = Path("outputs/data_exploration/all_matches_table.xlsx")            # all matched images, before classifier
MICRO_MATCH_OLD = Path("outputs/data_exploration/microscopic_match_table.xlsx")      # only images classified microscopic
MICRO_MATCH_NEW = Path("outputs/data_exploration/microscopic_match_table_since_april26.xlsx")
MERGED_TABLE = Path("data/microscopic_match_table_extended_merged_withsvi.xlsx")    # final table (old + new, with SVI)

PHASE_CONTRAST_CSV = Path("data/PhaseContrast Classifier/microscopyClassifications_OCR_clean_merged.csv")

OUTPUT_PATH = Path("outputs/data_exploration/dataset_overview_counts.xlsx")

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
DAY_DIFF_MAX = 14  # same filter as in match_recent_experiment.py

summary = []  # rows: (section, item, value)


def report(section, item, value):
    summary.append({"section": section, "item": item, "value": value})
    print(f"  {item:<75} {value}")


def header(title):
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")


def clean_ids(series):
    """Normalise order/labo numbers to stripped strings, drop empty values."""
    s = series.dropna().astype(str).str.strip()
    s = s.str.replace(r"\.0$", "", regex=True)
    return s[(s != "") & (s.str.lower() != "nan")]


def count_images(folder):
    n_images, n_other = 0, 0
    for root, _, filenames in os.walk(folder):
        for f in filenames:
            fl = f.lower()
            if fl in ("thumbs.db", ".ds_store"):
                continue
            if fl.endswith(IMAGE_EXTENSIONS):
                n_images += 1
            else:
                n_other += 1
    return n_images, n_other


def non_empty(df, col):
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    s = df[col]
    return s.notna() & (s.astype(str).str.strip() != "")


# ============================================================================
# 1. INSPECTIONS
# ============================================================================
header("1. INSPECTIONS (overview Excel files)")

overview_new = pd.read_excel(EXCEL_NEW, sheet_name="Overzicht")
old_sheets = pd.read_excel(
    EXCEL_OLD,
    sheet_name=["Overzicht", "Probleem_overzicht", "Probleem_monster", "Foto_detail", "LaboNr_mapping"],
)
overview_old = old_sheets["Overzicht"]

orders_new = set(clean_ids(overview_new["order_nr"]))
orders_old = set(clean_ids(overview_old["order_nr"]))
orders_all = orders_new | orders_old

print(f"\n{EXCEL_NEW.name}")
report("inspections", "aanvulling tot sept 2026 - rows in Overzicht", len(overview_new))
report("inspections", "aanvulling tot sept 2026 - unique order_nr", len(orders_new))

print(f"\n{EXCEL_OLD.name}")
report("inspections", "slims + access - rows in Overzicht", len(overview_old))
report("inspections", "slims + access - unique order_nr", len(orders_old))
report("inspections", "slims + access - Probleem_overzicht rows (Access problems)", len(old_sheets["Probleem_overzicht"]))
report("inspections", "slims + access - Probleem_monster rows (samples linked to a problem)", len(old_sheets["Probleem_monster"]))
report("inspections", "slims + access - Foto_detail rows (photos registered in Access)", len(old_sheets["Foto_detail"]))

print("\nCombined")
report("inspections", "order_nr in both files (overlap)", len(orders_new & orders_old))
report("inspections", "order_nr only in aanvulling tot sept 2026 (new)", len(orders_new - orders_old))
report("inspections", "TOTAL unique inspections (order_nr) over both files", len(orders_all))


# ============================================================================
# 2. IMAGES: on disk, microscopic vs non-microscopic
# ============================================================================
header("2. IMAGES")

print("\nImage files on disk (all images, matched or not)")
total_on_disk = 0
for name, folder in IMAGE_FOLDERS.items():
    if not folder.exists():
        report("images on disk", f"{name}: folder not found", "-")
        continue
    n_img, n_other = count_images(folder)
    total_on_disk += n_img
    report("images on disk", f"{name}: image files", n_img)
    report("images on disk", f"{name}: other files (pdf, docx, ...)", n_other)
report("images on disk", "TOTAL image files on disk (incl. images extracted from pdf/docx)", total_on_disk)

# --- matched images, classified by the microscopic image classifier ---------
all_old = pd.read_excel(ALL_MATCHES_OLD)
micro_old = pd.read_excel(MICRO_MATCH_OLD)
micro_new = pd.read_excel(MICRO_MATCH_NEW)

all_old_filtered = all_old[~(all_old["day_diff"] > DAY_DIFF_MAX)]
imgs_matched_old = set(all_old_filtered["image_path"].astype(str))
imgs_micro_old = set(micro_old["image_path"].astype(str))
imgs_micro_new = set(micro_new["image_path"].astype(str))

print("\nHistorical data (first matching round) - images matched to an inspection")
report("microscopic vs non-microscopic", "historical: matched images (all, before day filter)", all_old["image_path"].nunique())
report("microscopic vs non-microscopic", f"historical: matched images (day_diff <= {DAY_DIFF_MAX} or unknown) -> input classifier", len(imgs_matched_old))
report("microscopic vs non-microscopic", "historical: classified MICROSCOPIC", len(imgs_micro_old))
report("microscopic vs non-microscopic", "historical: classified NON-microscopic (or unreadable)", len(imgs_matched_old - imgs_micro_old))

print("\nNew data (since April 2026)")
report("microscopic vs non-microscopic", "new: classified MICROSCOPIC", len(imgs_micro_new))
report(
    "microscopic vs non-microscopic",
    "new: classified NON-microscopic",
    "not saved (all_matches table was not written for this run)",
)

report("microscopic vs non-microscopic", "TOTAL microscopic matched images (historical + new)", len(imgs_micro_old | imgs_micro_new))

# --- phase contrast vs no phase contrast (within the microscopic images) ----
if PHASE_CONTRAST_CSV.exists():
    pc = pd.read_csv(PHASE_CONTRAST_CSV)
    print("\nPhase contrast classifier (on microscopic images)")
    report("phase contrast", "images classified", pc["image_path"].nunique())
    for cat, n in pc.drop_duplicates("image_path")["classification_category"].value_counts().items():
        report("phase contrast", f"  {cat}", n)


# ============================================================================
# 3. LINK INSPECTIONS <-> IMAGES  (final merged table)
# ============================================================================
header("3. INSPECTIONS LINKED TO IMAGES (final merged table)")

merged = pd.read_excel(MERGED_TABLE)
merged["order_nr"] = merged["order_nr"].astype(str).str.strip()
orders_with_images = set(merged["order_nr"])

report("linkage", "microscopic images in merged table (rows)", len(merged))
report("linkage", "unique microscopic images", merged["image_path"].nunique())
report("linkage", "inspections (order_nr) with >= 1 microscopic image", len(orders_with_images))
report(
    "linkage",
    "  % of all inspections that have images",
    f"{100 * len(orders_with_images & orders_all) / len(orders_all):.1f}%",
)
report("linkage", "  of which in aanvulling tot sept 2026", len(orders_with_images & orders_new))
report("linkage", "  of which in slims + access", len(orders_with_images & orders_old))
report("linkage", "inspections WITHOUT any (microscopic) image", len(orders_all - orders_with_images))
imgs_per_order = merged.groupby("order_nr")["image_path"].nunique()
report("linkage", "images per inspection: median / mean / max",
       f"{imgs_per_order.median():.0f} / {imgs_per_order.mean():.1f} / {imgs_per_order.max()}")

# --- additional information available per image -----------------------------
print("\nImages for which we have additional information")
info_columns = {
    "advice text (advies_tekst)": "advies_tekst",
    "SVI (Aquafin timeseries)": "SVI",
    "SVI (lab, SVI)": "Slibvolume-index (SVI) [mL/g]",
    "filament abundance (SSCO_FIG_2)": "Semikwantitatieve beoordeling (SSCO_FIG_2)",
    "effect on floc structure (EFVS_FIG_2)": "Effect op vlokstructuur (EFVS_FIG_2)",
    "floc size (VGR)": "Vlokgrootte (VGR)",
    "floc structure (STRU_VMF_2)": "Structuur (STRU_VMF_2)",
    "Access photo info (foto_onderwerpen)": "foto_onderwerpen",
}
for label, col in info_columns.items():
    mask = non_empty(merged, col)
    if col not in merged.columns:
        report("additional info", f"{label}: column not in table", "-")
        continue
    report(
        "additional info",
        f"{label}: images / inspections",
        f"{mask.sum()} / {merged.loc[mask, 'order_nr'].nunique()}",
    )

# --- link to the old Access 'Probleem' database -----------------------------
pm = old_sheets["Probleem_monster"]
probleem_orders = set(clean_ids(pm["slims_order_nr"]))
probleem_labo = set(clean_ids(pm["oud_labo_nummer"]))
labo_col = merged["labo_nummer"] if "labo_nummer" in merged.columns else pd.Series(index=merged.index, dtype=object)
labo_col = labo_col.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
probleem_mask = merged["order_nr"].isin(probleem_orders) | labo_col.isin(probleem_labo)
report(
    "additional info",
    "linked to an Access problem (Probleem_monster): images / inspections",
    f"{probleem_mask.sum()} / {merged.loc[probleem_mask, 'order_nr'].nunique()}",
)

any_info = pd.Series(False, index=merged.index)
for col in info_columns.values():
    any_info |= non_empty(merged, col)
any_info |= probleem_mask
report("additional info", "images with AT LEAST ONE of the above", f"{any_info.sum()} / {len(merged)}")


# ============================================================================
# Save summary
# ============================================================================
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(summary).to_excel(OUTPUT_PATH, index=False)
print(f"\nSummary saved to {OUTPUT_PATH}")
