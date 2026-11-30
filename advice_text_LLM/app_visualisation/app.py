"""
Advice-text visualisation app.

Shows, per inspection, all microscopy images together with the advice text
(advies_tekst) written for that inspection.

Grouping
--------
Every order_nr has exactly one advice text, but some advice texts are shared by
several orders (e.g. one combined report for "straat 1" and "straat 2").
Images are therefore grouped by advice text: one group = one advice text plus
all images of all order_nrs that carry that text.

Run:  python advice_text_LLM/app_visualisation/app.py
Open: http://127.0.0.1:8001
"""

from pathlib import Path
import re

import pandas as pd
from flask import Flask, render_template, request, send_file, abort


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parents[1]  # image paths in the Excel files are relative to this

EXCEL_FILES = [
    REPO_DIR / "data" / "microscopic_match_table_extended.xlsx",
    REPO_DIR / "data" / "microscopic_match_table_extended_since_april2026.xlsx",
]

COLUMNS = [
    "image_path",
    "order_nr",
    "advies_tekst",
    "installatie_naam",
    "monster_id_klant",
    "reden_monstername",
    "omschrijving_reden",
    "datum_monstername",
    "microscopic_prob",
]

app = Flask(__name__)


# ---------------------------------------------------------------------
# Load + group data
# ---------------------------------------------------------------------

def clean_advice(text):
    """Normalise whitespace so the advice text reads well in the browser."""
    text = str(text).replace("\xa0", " ").replace("\r\n", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse runs of blank lines
    return text.strip()


def load_groups():

    frames = []
    for f in EXCEL_FILES:
        df = pd.read_excel(f, usecols=lambda c: c in COLUMNS)
        df["source_file"] = f.name
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)

    # Only inspections with advice text
    df = df[df["advies_tekst"].notna()].copy()
    df["advies_tekst"] = df["advies_tekst"].astype(str)
    df = df[df["advies_tekst"].str.strip() != ""]

    # Some rows appear in both Excel files. Deduplicate per (image, order):
    # an image matched to two different orders is kept for both inspections.
    df = df.drop_duplicates(subset=["image_path", "order_nr"], keep="first")

    df["datum_monstername"] = pd.to_datetime(df["datum_monstername"], errors="coerce")
    df["image_path"] = df["image_path"].astype(str)

    groups = []
    for advice, g in df.groupby("advies_tekst", sort=False):

        g = g.sort_values(["datum_monstername", "order_nr", "image_path"])
        dates = g["datum_monstername"].dropna()

        groups.append({
            "advice": clean_advice(advice),
            "orders": sorted(g["order_nr"].astype(str).unique()),
            "installations": sorted(g["installatie_naam"].dropna().astype(str).unique()),
            "sample_ids": sorted(g["monster_id_klant"].dropna().astype(str).unique()),
            "reasons": sorted(g["reden_monstername"].dropna().astype(str).unique()),
            "reason_descriptions": sorted(
                g["omschrijving_reden"].dropna().astype(str).str.strip().replace("", pd.NA).dropna().unique()
            ),
            "date_min": dates.min() if not dates.empty else pd.NaT,
            "date_max": dates.max() if not dates.empty else pd.NaT,
            "sources": sorted(g["source_file"].unique()),
            "images": [
                {
                    "path": row.image_path,
                    "order_nr": str(row.order_nr),
                    "prob": row.microscopic_prob,
                    "exists": (REPO_DIR / row.image_path).exists(),
                }
                for row in g.itertuples()
            ],
        })

    # Chronological order (most recent first), undated groups at the end
    groups.sort(
        key=lambda x: (
            pd.isna(x["date_min"]),
            0 if pd.isna(x["date_min"]) else -x["date_min"].value,
        )
    )

    # Flat lookup table for serving images by id
    image_paths = []
    for gid, grp in enumerate(groups):
        grp["id"] = gid
        grp["search_blob"] = " ".join(
            [grp["advice"]] + grp["orders"] + grp["installations"] + grp["sample_ids"]
            + grp["reasons"] + grp["reason_descriptions"]
        ).lower()
        for img in grp["images"]:
            img["id"] = len(image_paths)
            image_paths.append(img["path"])

    return groups, image_paths


print("Loading Excel files ...")
GROUPS, IMAGE_PATHS = load_groups()


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def filter_groups(search):

    if not search:
        return GROUPS

    terms = search.lower().split()
    return [g for g in GROUPS if all(t in g["search_blob"] for t in terms)]


def fmt_date(d):
    return "" if pd.isna(d) else d.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------

@app.route("/image/<int:image_id>")
def serve_image(image_id):

    if not 0 <= image_id < len(IMAGE_PATHS):
        abort(404)

    path = REPO_DIR / IMAGE_PATHS[image_id]
    if not path.exists():
        abort(404)

    return send_file(path)


@app.route("/")
def index():

    search = request.args.get("search", "").strip()
    index = request.args.get("index", default=0, type=int)
    order = request.args.get("order", "").strip()

    results = filter_groups(search)
    total = len(results)

    if total == 0:
        return render_template("index.html", group=None, search=search, total=0, current=0)

    # Jump directly to the group containing an order_nr
    if order:
        for i, g in enumerate(results):
            if order.upper() in g["orders"]:
                index = i
                break

    index = max(0, min(index, total - 1))
    group = results[index]

    date_str = fmt_date(group["date_min"])
    if fmt_date(group["date_max"]) != date_str:
        date_str += " – " + fmt_date(group["date_max"])

    return render_template(
        "index.html",
        group=group,
        date_str=date_str,
        n_images=len(group["images"]),
        search=search,
        total=total,
        current=index,
        total_groups=len(GROUPS),
    )


# ---------------------------------------------------------------------
# Start
# ---------------------------------------------------------------------

if __name__ == "__main__":

    n_img = sum(len(g["images"]) for g in GROUPS)
    n_missing = sum(not i["exists"] for g in GROUPS for i in g["images"])

    print()
    print("Advice Text Visualisation")
    print("-------------------------")
    for f in EXCEL_FILES:
        print(f"Excel file: {f}")
    print(f"Groups (unique advice texts): {len(GROUPS)}")
    print(f"Images: {n_img}  (missing on disk: {n_missing})")
    print()
    print("Open http://127.0.0.1:8001")
    print()

    app.run(host="127.0.0.1", port=8001, debug=True, use_reloader=False)
