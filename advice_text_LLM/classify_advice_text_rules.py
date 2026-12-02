"""
Flag advice texts that need manual checking, using rules only (no LLM).

Steps:
1. Formatting-only cleaning (separator lines, non-breaking spaces, blank lines).
2. Split the text into 'commentaar', 'besluit' and 'acties' using the section
   headings (e.g. "Commentaar:", "Besluit:", "Eventuele acties (...):").
   The sections are verbatim slices of the cleaned text, headings included.
3. Assign one category per text:
     onvolledig        empty / only headings / very little content
     enkel_verwijzing  content is only a reference ("Zie M214865_Overzichtsbijlage")
     algemeen          the same text (ignoring numbers) occurs for several orders
     geen_koppen       no recognised section headings, so it can't be split
     geen_besluit      observations, but no besluit or acties section
     bruikbaar         commentaar + besluit/acties present
4. Write an Excel file with all columns + `needs_check`, flagged rows on top.

Usage:
    python classify_advice_text_rules.py --limit 20   # quick test on 20 rows
    python classify_advice_text_rules.py              # all rows
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "advice_text_LLM" / "overview_advice_text.xlsx"
OUTPUT_FILE = ROOT / "advice_text_LLM" / "advice_text_classified_rules.xlsx"

ID_COL = "order_nr"
TEXT_COL = "advies_tekst"
CLEAN_COL = "advies_tekst_clean"

SECTIONS = ["commentaar", "besluit", "acties"]
MIN_WORDS = 20           # flag texts with fewer words than this
MIN_CONTENT_WORDS = 5    # fewer non-heading words than this -> onvolledig
MAX_REF_WORDS = 15       # a reference-only text has at most this many content words
MIN_TEMPLATE_COUNT = 3   # identical text in >= this many orders -> algemeen

# first word(s) of a heading -> section it starts
HEADING_KEYWORDS = {
    "commentaar": "commentaar",
    "voornaamste waarnemingen": "commentaar",
    "waarnemingen": "commentaar",
    "besluit": "besluit",
    "conclusie": "besluit",
    "eventuele acties": "acties",
    "eventueel acties": "acties",
    "acties": "acties",
    "actie": "acties",
    "advies": "acties",
}
_KW = "|".join(sorted(map(re.escape, HEADING_KEYWORDS), key=len, reverse=True))
# heading with colon, possibly followed by text on the same line:
#   "Besluit:", "Eventuele acties (af te stemmen met ...):", "Commentaar & besluit: tekst",
#   "COMMENTAAR =>"
HEADING_COLON_RE = re.compile(
    rf"^\W*(?P<kw>{_KW})\b(?P<rest>[^:\n=]{{0,80}})(:|=>)", re.IGNORECASE
)
# heading without colon must be the whole line: "Eventuele acties", "Commentaar"
HEADING_BARE_RE = re.compile(
    rf"^\W*(?P<kw>{_KW})\b(?P<rest>\s*(\([^)]*\)|(&|en)\s+\w+)?)\s*$", re.IGNORECASE
)
SECTION_WORD_RE = re.compile(r"besluit|conclusie|acties?|advies|commentaar|waarneming", re.IGNORECASE)

REFERENCE_RE = re.compile(
    r"\bzie\b|bijlage|\bM\d{5,}|referentie|rapport|word-?document|\.docx?\b", re.IGNORECASE
)


def clean_text(text: str) -> str:
    """Formatting-only cleaning; does not change the wording."""
    text = str(text).replace("\xa0", " ").replace("​", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    # separator lines like "-----", "=====" or "_______      _"
    lines = [line for line in lines if not re.fullmatch(r"\s*[_\-=*][_\-=*\s]{2,}", line)]
    text = "\n".join(lines)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def match_heading(line: str):
    """Return (section, heading_part, combined) if the line starts with a heading, else None."""
    m = HEADING_COLON_RE.match(line) or HEADING_BARE_RE.match(line)
    if not m:
        return None
    section = HEADING_KEYWORDS[re.sub(r"\s+", " ", m["kw"].lower())]
    combined = bool(SECTION_WORD_RE.search(m["rest"]))  # e.g. "Commentaar & besluit"
    return section, line[: m.end()], combined


def split_sections(text: str) -> dict:
    """Split text into sections by heading. Text before the first heading goes to commentaar."""
    parts = {s: [] for s in SECTIONS}
    content_lines = []          # text without the heading parts, for word counts
    current = "commentaar"
    n_headings = 0
    combined = []
    for line in text.split("\n"):
        h = match_heading(line)
        if h:
            current, heading_part, is_combined = h
            n_headings += 1
            if is_combined:
                combined.append(heading_part.strip())
            content_lines.append(line[len(heading_part):])
        else:
            content_lines.append(line)
        parts[current].append(line)
    out = {s: "\n".join(parts[s]).strip() for s in SECTIONS}
    out["n_headings"] = n_headings
    out["combined_headings"] = "; ".join(combined)
    out["content"] = " ".join(" ".join(content_lines).split())
    return out


def section_content_words(section_text: str) -> int:
    """Number of words in a section, excluding its heading(s)."""
    n = 0
    for line in section_text.split("\n"):
        h = match_heading(line)
        n += len((line[len(h[1]):] if h else line).split())
    return n


def template_key(text: str) -> str:
    """Normalise a text so that copies differing only in numbers/sample ids match."""
    return re.sub(r"\d+", "#", " ".join(text.lower().split()))


def classify(row, template_counts) -> tuple[str, str]:
    n_content = len(row["content"].split())
    has_comm = section_content_words(row["commentaar"]) > 0
    has_besl = section_content_words(row["besluit"]) > 0
    has_act = section_content_words(row["acties"]) > 0
    combined = row["combined_headings"]

    if n_content <= MAX_REF_WORDS and REFERENCE_RE.search(row["content"]):
        return "enkel_verwijzing", f"korte tekst ({n_content} woorden) met enkel een verwijzing"
    if n_content < MIN_CONTENT_WORDS:
        return "onvolledig", f"slechts {n_content} woorden inhoud (zonder koppen)"
    if template_counts[row["template_key"]] >= MIN_TEMPLATE_COUNT:
        return "algemeen", f"identieke tekst bij {template_counts[row['template_key']]} orders"
    if row["n_headings"] == 0:
        return "geen_koppen", "geen herkende kop (Commentaar/Besluit/Acties)"
    # a combined heading like "Commentaar & besluit" means the besluit sits inside commentaar
    has_conclusion = has_besl or has_act or bool(combined)
    if not has_conclusion:
        return "geen_besluit", "geen besluit- of actiesdeel gevonden"
    if not has_comm:
        return "geen_commentaar", "besluit/acties aanwezig maar geen commentaar-deel"
    return "bruikbaar", "commentaar + besluit/acties aanwezig" + \
        (f" (gecombineerde kop: {combined})" if combined else "")


def rule_flags(row) -> list[str]:
    flags = []
    if row["n_words"] < MIN_WORDS:
        flags.append(f"<{MIN_WORDS}_woorden")
    if row["combined_headings"]:
        flags.append("gecombineerde_kop")
    for s in ("besluit", "acties"):
        n = section_content_words(row[s])
        if 0 < n <= MAX_REF_WORDS and REFERENCE_RE.search(row[s]):
            flags.append(f"{s}_enkel_verwijzing")
    if row["commentaar"] and not section_content_words(row["commentaar"]) and row["n_headings"]:
        flags.append("commentaar_leeg")
    return flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only process the first N rows")
    args = parser.parse_args()

    df = pd.read_excel(INPUT_FILE)
    df = df[df[TEXT_COL].notna()].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)

    df[CLEAN_COL] = df[TEXT_COL].map(clean_text)
    df["n_words"] = df[CLEAN_COL].str.split().str.len()
    split = pd.DataFrame(df[CLEAN_COL].map(split_sections).tolist(), index=df.index)
    df = pd.concat([df, split], axis=1)

    df["template_key"] = df[CLEAN_COL].map(template_key)
    template_counts = df["template_key"].value_counts()

    cat = df.apply(lambda r: classify(r, template_counts), axis=1)
    df["categorie"] = [c for c, _ in cat]
    df["reden"] = [r for _, r in cat]
    df["rule_flags"] = df.apply(lambda r: ", ".join(rule_flags(r)), axis=1)

    df["needs_check"] = (df["categorie"] != "bruikbaar") | (df["rule_flags"] != "")

    df = df.drop(columns=["template_key", "content"])
    df = df.sort_values(["needs_check", "categorie"], ascending=[False, True])
    df.to_excel(OUTPUT_FILE, index=False)

    print(df["categorie"].value_counts().to_string())
    flags = df["rule_flags"].str.split(", ").explode()
    print("\nRule flags:")
    print(flags[flags != ""].value_counts().to_string())
    print(f"\nNeeds check: {df['needs_check'].sum()} / {len(df)}")
    print(f"Wrote {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
