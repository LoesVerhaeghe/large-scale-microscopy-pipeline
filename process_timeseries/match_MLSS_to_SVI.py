import pandas as pd

# ---------------------------------------------------------
# Settings
# ---------------------------------------------------------

csv_path = "data/Aquafin data (vertrouwelijk NDA)-ORIGINAL/MLSS_turbiditeit_SVI_ZS_alle_zuiveringen.csv"
# svi_match_path = "data/microscopic_match_table_extended_since_april2026_withsvi.xlsx"  # output of match_SVI_to_excel.py
# output_path = "data/microscopic_match_table_extended_since_april2026_withsvi_withmlss.xlsx"
svi_match_path = "data/microscopic_match_table_extended_withsvi.xlsx"  # output of match_SVI_to_excel.py
output_path = "data/microscopic_match_table_extended_withsvi_withmlss.xlsx"

# MLSS columns in order of priority: a later column is only used when the
# earlier ones have no measurement within MAX_DAY_DIFF days of the SVI date.
MLSS_PRIORITY = ["MLSS", "MLSS_maandrapport", "MLSS_schep"]
MAX_DAY_DIFF = 3  # days (inclusive)


# ---------------------------------------------------------
# 1. Prepare measurement data (long -> wide, see check_timeseries.py)
# ---------------------------------------------------------

df_timeseries = pd.read_csv(csv_path)
df_timeseries["datum"] = pd.to_datetime(df_timeseries["datum"], errors="coerce")
df_timeseries["waarde_num"] = pd.to_numeric(df_timeseries["waarde"], errors="coerce")

# fix duplicates
df_clean = (
    df_timeseries.groupby(["installatie", "datum", "parameter"], as_index=False)
    .agg(waarde=("waarde_num", "mean"))
)

df_wide = (
    df_clean.pivot(index=["installatie", "datum"], columns="parameter", values="waarde")
    .reset_index()
)
df_wide.columns.name = None
df_wide["datum"] = df_wide["datum"].dt.normalize()

print("Timeseries shape:", df_wide.shape)


# ---------------------------------------------------------
# 2. Load the SVIs that were matched to images
# ---------------------------------------------------------

svi_matches = pd.read_excel(svi_match_path)
svi_matches["datum"] = pd.to_datetime(svi_matches["datum"], errors="coerce").dt.normalize()

# The SVI match file also carries MLSS columns measured on the exact SVI date;
# rename them so they don't clash with the matched MLSS below.
svi_matches = svi_matches.rename(
    columns={col: f"{col}_same_day_as_SVI" for col in MLSS_PRIORITY if col in svi_matches.columns}
)

# Unique SVI measurements (installation + date) that were matched to images
svi_keys = (
    svi_matches.loc[svi_matches["SVI"].notna(), ["installatie", "datum"]]
    .dropna()
    .drop_duplicates()
    .sort_values("datum")
    .reset_index(drop=True)
)
print("Unique SVI measurements matched to images:", len(svi_keys))


# ---------------------------------------------------------
# 3. Find the closest MLSS measurement for every SVI
# ---------------------------------------------------------

tolerance = pd.Timedelta(days=MAX_DAY_DIFF)
mlss_match = svi_keys.copy()
mlss_match["MLSS_matched"] = pd.NA
mlss_match["MLSS_source"] = pd.NA
mlss_match["MLSS_datum"] = pd.NaT
mlss_match["day_diff_MLSS"] = pd.NA

for mlss_col in MLSS_PRIORITY:
    measurements = (
        df_wide.loc[df_wide[mlss_col].notna(), ["installatie", "datum", mlss_col]]
        .rename(columns={"datum": "MLSS_datum_candidate", mlss_col: "MLSS_candidate"})
        .sort_values("MLSS_datum_candidate")
    )

    closest = pd.merge_asof(
        svi_keys,
        measurements,
        left_on="datum",
        right_on="MLSS_datum_candidate",
        by="installatie",
        direction="nearest",
        tolerance=tolerance,
    )

    # only fill SVIs that did not get a match from a higher-priority column
    fill = mlss_match["MLSS_matched"].isna() & closest["MLSS_candidate"].notna()
    mlss_match.loc[fill, "MLSS_matched"] = closest.loc[fill, "MLSS_candidate"]
    mlss_match.loc[fill, "MLSS_source"] = mlss_col
    mlss_match.loc[fill, "MLSS_datum"] = closest.loc[fill, "MLSS_datum_candidate"]
    mlss_match.loc[fill, "day_diff_MLSS"] = (
        closest.loc[fill, "MLSS_datum_candidate"] - closest.loc[fill, "datum"]
    ).dt.days

    print(f"Matched via {mlss_col}: {int(fill.sum())}")

mlss_match["MLSS_matched"] = pd.to_numeric(mlss_match["MLSS_matched"])
mlss_match["day_diff_MLSS"] = pd.to_numeric(mlss_match["day_diff_MLSS"]).astype("Int64")
print(
    f"SVIs with an MLSS match: {mlss_match['MLSS_matched'].notna().sum()}/{len(mlss_match)}"
)


# ---------------------------------------------------------
# 4. Add the matched MLSS to the image match table
# ---------------------------------------------------------

svi_matches_with_mlss = svi_matches.merge(
    mlss_match, on=["installatie", "datum"], how="left"
)

print(
    "Image rows with SVI and MLSS:",
    int((svi_matches_with_mlss["SVI"].notna() & svi_matches_with_mlss["MLSS_matched"].notna()).sum()),
    "/",
    len(svi_matches_with_mlss),
)

svi_matches_with_mlss.to_excel(output_path, index=False)
print(f"Saved to {output_path}")
