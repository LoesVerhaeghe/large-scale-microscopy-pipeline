"""
Statistics about the advice texts (advies_tekst) and the microscopy images
linked to them.

Uses the same data and grouping as app_visualisation/app.py:
- both microscopic match tables are combined
- only rows with an advice text are kept
- duplicates are removed per (image_path, order_nr)
- one "inspection" = one unique advice text (+ all order_nrs sharing it)

Run:  python advice_text_LLM/advice_text_statistics.py
Writes a per-inspection table to advice_text_LLM/advice_text_statistics.csv
"""

from pathlib import Path
import re

import pandas as pd


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent

EXCEL_FILES = [
    REPO_DIR / "data" / "microscopic_match_table_extended.xlsx",
    REPO_DIR / "data" / "microscopic_match_table_extended_since_april2026.xlsx",
]

OUTPUT_CSV = SCRIPT_DIR / "advice_text_statistics.csv"

COLUMNS = [
    "image_path",
    "order_nr",
    "advies_tekst",
    "installatie_naam",
    "reden_monstername",
    "datum_monstername",
]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def clean_advice(text):
    """Same whitespace normalisation as in the visualisation app."""
    text = str(text).replace("\xa0", " ").replace("\r\n", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def describe(series, name, decimals=1):
    s = series.astype(float)
    print(
        f"  {name:<28}"
        f" mean {s.mean():>8.{decimals}f}"
        f" | std {s.std():>8.{decimals}f}"
        f" | median {s.median():>8.{decimals}f}"
        f" | min {s.min():>7.0f}"
        f" | max {s.max():>7.0f}"
    )


def header(title):
    print()
    print(title)
    print("-" * len(title))


# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------

def load_data():

    frames = []
    for f in EXCEL_FILES:
        df = pd.read_excel(f, usecols=lambda c: c in COLUMNS)
        df["source_file"] = f.name
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    n_rows_total = len(df)

    df = df[df["advies_tekst"].notna()].copy()
    df["advies_tekst"] = df["advies_tekst"].astype(str)
    df = df[df["advies_tekst"].str.strip() != ""]
    n_rows_advice = len(df)

    df = df.drop_duplicates(subset=["image_path", "order_nr"], keep="first")
    df["datum_monstername"] = pd.to_datetime(df["datum_monstername"], errors="coerce")
    df["image_exists"] = df["image_path"].astype(str).map(lambda p: (REPO_DIR / p).exists())

    return df, n_rows_total, n_rows_advice


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    print("Loading Excel files ...")
    df, n_rows_total, n_rows_advice = load_data()

    # One row per inspection (= unique advice text)
    groups = (
        df.groupby("advies_tekst")
        .agg(
            n_orders=("order_nr", "nunique"),
            orders=("order_nr", lambda s: ", ".join(sorted(s.astype(str).unique()))),
            n_images=("image_path", "nunique"),
            n_images_on_disk=("image_exists", "sum"),
            installation=("installatie_naam", lambda s: ", ".join(sorted(s.dropna().astype(str).unique()))),
            reden_monstername=("reden_monstername", lambda s: ", ".join(sorted(s.dropna().astype(str).unique()))),
            date=("datum_monstername", "min"),
        )
        .reset_index()
    )

    groups["advice_clean"] = groups["advies_tekst"].map(clean_advice)
    groups["n_chars"] = groups["advice_clean"].str.len()
    groups["n_words"] = groups["advice_clean"].str.split().str.len()
    groups["n_lines"] = groups["advice_clean"].map(
        lambda t: sum(1 for line in t.split("\n") if line.strip())
    )
    groups["year"] = groups["date"].dt.year

    # -------------------------------------------------------------
    # Overview
    # -------------------------------------------------------------

    header("Overview")
    print(f"  Rows in both Excel files:                 {n_rows_total}")
    print(f"  Rows with advice text:                    {n_rows_advice}")
    print(f"  Unique (image, order) rows with advice:   {len(df)}")
    print(f"  Unique order_nrs with advice:             {df['order_nr'].nunique()}")
    print(f"  Unique advice texts (= inspections):      {len(groups)}")
    print(f"  Advice texts shared by >1 order_nr:       {(groups['n_orders'] > 1).sum()}")
    print(f"  Unique images with advice:                {df['image_path'].nunique()}")
    print(f"  ... of which found on disk:               "
          f"{df.drop_duplicates('image_path')['image_exists'].sum()}")
    print(f"  Images linked to >1 order_nr:             "
          f"{(df.groupby('image_path')['order_nr'].nunique() > 1).sum()}")
    print(f"  Installations:                            {df['installatie_naam'].nunique()}")

    # -------------------------------------------------------------
    # Advice text length
    # -------------------------------------------------------------

    header("Advice text length (per unique advice text, after whitespace cleaning)")
    describe(groups["n_chars"], "characters")
    describe(groups["n_words"], "words")
    describe(groups["n_lines"], "non-empty lines")

    print()
    print("  Word-count distribution:")
    bins = [0, 25, 50, 100, 200, 400, 800, float("inf")]
    labels = ["<25", "25-49", "50-99", "100-199", "200-399", "400-799", ">=800"]
    counts = pd.cut(groups["n_words"], bins=bins, labels=labels, right=False).value_counts().sort_index()
    for label, n in counts.items():
        print(f"    {label:>8} words: {n:>5}  ({n / len(groups):5.1%})")

    # -------------------------------------------------------------
    # Images per advice text
    # -------------------------------------------------------------

    header("Images per advice text")
    describe(groups["n_images"], "images")
    describe(groups["n_images_on_disk"], "images found on disk")
    print(f"  Advice texts with 0 images on disk:   {(groups['n_images_on_disk'] == 0).sum()}")
    print(f"  Advice texts with only 1 image:       {(groups['n_images'] == 1).sum()}")

    print()
    print("  Images-per-text distribution:")
    bins = [1, 2, 5, 10, 20, 50, float("inf")]
    labels = ["1", "2-4", "5-9", "10-19", "20-49", ">=50"]
    counts = pd.cut(groups["n_images"], bins=bins, labels=labels, right=False).value_counts().sort_index()
    for label, n in counts.items():
        print(f"    {label:>6} images: {n:>5}  ({n / len(groups):5.1%})")

    # -------------------------------------------------------------
    # Breakdown per year and per reason
    # -------------------------------------------------------------

    header("Per sampling year")
    per_year = groups.groupby("year").agg(
        advice_texts=("advies_tekst", "size"),
        images=("n_images", "sum"),
        mean_words=("n_words", "mean"),
        std_words=("n_words", "std"),
    )
    per_year.index = per_year.index.map(lambda y: "unknown" if pd.isna(y) else str(int(y)))
    print(per_year.round(1).to_string())

    header("Per reden_monstername")
    per_reason = (
        groups.assign(reden_monstername=groups["reden_monstername"].replace("", "unknown"))
        .groupby("reden_monstername")
        .agg(
            advice_texts=("advies_tekst", "size"),
            images=("n_images", "sum"),
            mean_words=("n_words", "mean"),
        )
        .sort_values("advice_texts", ascending=False)
    )
    print(per_reason.round(1).to_string())

    header("Top 10 installations (by number of advice texts)")
    top_inst = (
        groups["installation"].replace("", "unknown").value_counts().head(10)
    )
    print(top_inst.to_string())

    # -------------------------------------------------------------
    # Very short texts: often only a reference to an attachment
    # -------------------------------------------------------------

    header("Shortest advice texts (often only a reference to an attachment)")
    for _, r in groups.nsmallest(10, "n_chars").iterrows():
        preview = r["advice_clean"].replace("\n", " ")[:90]
        print(f"  {r['n_words']:>3} words | {r['orders'][:20]:<20} | {preview}")

    # -------------------------------------------------------------
    # Save per-inspection table
    # -------------------------------------------------------------

    # groups.drop(columns=["advies_tekst"]).sort_values("date").to_csv(
    #     OUTPUT_CSV, index=False, encoding="utf-8-sig"
    # )
    # print()
    # print(f"Per-inspection table written to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
