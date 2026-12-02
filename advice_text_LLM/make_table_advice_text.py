"""
Make one overview table of advice texts, one row per experiment (order_nr).

Columns:
- order_nr
- image_path: all image paths of this inspection, comma-separated
- monster_id_klant
- wijze_monstername
- reden_monstername
- omschrijving_reden
- Zwevende stoffen in mengvloeistof (MLS) [g/L]
- advies_tekst

Only experiments with a non-empty advice text are kept.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILES = [
    ROOT / "data" / "microscopic_match_table_extended_withsvi_withmlss.xlsx",
    ROOT / "data" / "microscopic_match_table_extended_since_april2026_withsvi_withmlss.xlsx",
]
OUTPUT_FILE = ROOT / "advice_text_LLM" / "overview_advice_text.xlsx"

ID_COL = "order_nr"
IMAGE_COL = "image_path"
META_COLS = [
    "monster_id_klant",
    "wijze_monstername",
    "reden_monstername",
    "omschrijving_reden",
    "Zwevende stoffen in mengvloeistof (MLS) [g/L]",
    "SVI",
    "advies_tekst",
]
USECOLS = [ID_COL, IMAGE_COL] + META_COLS


def join_unique(values: pd.Series) -> str:
    """Join unique, non-empty values (order preserved) with a comma."""
    vals = [str(v).strip() for v in values.dropna()]
    return ", ".join(dict.fromkeys(v for v in vals if v))


def first_non_null(values: pd.Series):
    values = values.dropna()
    return values.iloc[0] if len(values) else pd.NA


df = pd.concat(
    [pd.read_excel(f, usecols=USECOLS) for f in INPUT_FILES],
    ignore_index=True,
)
print(f"Loaded {len(df)} rows from {len(INPUT_FILES)} files")

# Drop rows without order_nr or advice text
df["advies_tekst"] = df["advies_tekst"].astype("string").str.strip()
df = df[df[ID_COL].notna() & df["advies_tekst"].notna() & (df["advies_tekst"] != "")]

# Warn if an experiment has more than one distinct value for a metadata column
n_unique = df.groupby(ID_COL)[META_COLS].nunique()
for col in META_COLS:
    n_conflict = (n_unique[col] > 1).sum()
    if n_conflict:
        print(f"Warning: {n_conflict} experiments have multiple values for '{col}' (first one kept)")

agg = {IMAGE_COL: join_unique, **{c: first_non_null for c in META_COLS}}
overview = df.groupby(ID_COL, sort=True).agg(agg).reset_index()
overview = overview[USECOLS]

# overview.to_excel(OUTPUT_FILE, index=False)
# print(f"Wrote {len(overview)} experiments to {OUTPUT_FILE}")

# # _______________________________________________________
# # clean table 

# MIN_WORDS = 25

# overview["n_words"] = overview["advies_tekst"].str.split().str.len()
# short = overview[overview["n_words"] < MIN_WORDS]

# print(f"\n{len(short)} advice texts with fewer than {MIN_WORDS} words:\n")
# for _, row in short.iterrows():
#     print(f"[{row[ID_COL]}] ({row['n_words']} words): {row['advies_tekst']}")

# MIN_WORDS = 20
# MAX_WORDS = 25

# overview["n_words"] = overview["advies_tekst"].str.split().str.len()
# short = overview[(overview["n_words"] >= MIN_WORDS) & (overview["n_words"] <= MAX_WORDS)]

# print(f"\n{len(short)} advice texts with between {MIN_WORDS} and {MAX_WORDS} words:\n")
# for _, row in short.iterrows():
#     print(f"[{row[ID_COL]}] ({row['n_words']} words): {row['advies_tekst']}")

# # the advice text shorter than 20 words are mostly not useful, so we remove them from the overview table
# overview = overview[overview["n_words"] >= MIN_WORDS]

