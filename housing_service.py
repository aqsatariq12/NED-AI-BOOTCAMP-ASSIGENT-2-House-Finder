
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


# Standardize neighborhood names
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]


# =========================================================
# TASK 1: ETL PIPELINE
# =========================================================

def run_housing_etl(areas_df, raw_listings_df, db_path):

    # Step 1: Copy raw data (never modify original data)
    clean = raw_listings_df.copy()

    report = {
        "raw_listings": len(clean)
    }

    # Step 2: Remove duplicate listing IDs
    before = len(clean)

    clean = clean.drop_duplicates(
        subset=["listing_id"],
        keep="first"
    )

    report["duplicates_removed"] = before - len(clean)

    # Step 3: Standardize neighborhood names
    clean["area_name"] = (
        clean["area_raw"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(AREA_MAP)
    )

    # Step 4: Attach area IDs
    area_lookup = dict(
        zip(areas_df["area_name"], areas_df["area_id"])
    )

    clean["area_id"] = clean["area_name"].map(area_lookup)

    # Step 5: Remove negative or zero prices
    before = len(clean)

    clean = clean[clean["price_crore"] > 0].copy()

    report["negative_prices_dropped"] = before - len(clean)

    # Step 6: Calculate IQR upper limit
    q1 = clean["price_crore"].quantile(0.25)
    q3 = clean["price_crore"].quantile(0.75)

    iqr = q3 - q1

    upper_limit = q3 + 1.5 * iqr

    # Remove unusually high prices
    before = len(clean)

    clean = clean[
        clean["price_crore"] <= upper_limit
    ].copy()

    report["outlier_prices_dropped"] = before - len(clean)

    # Step 7: Keep missing year_built values
    report["missing_year_built_kept"] = int(
        clean["year_built"].isna().sum()
    )

    report["clean_listings"] = len(clean)

    # Step 8: Select required columns
    clean = clean[
        [
            "listing_id",
            "title",
            "area_id",
            "area_name",
            "bedrooms",
            "baths",
            "sqft",
            "price_crore",
            "year_built",
        ]
    ]

    # Step 9: Create database directory if needed
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Step 10: Save data into SQLite
    with sqlite3.connect(db_path) as conn:

        areas_df.to_sql(
            "areas",
            conn,
            if_exists="replace",
            index=False
        )

        clean.to_sql(
            "listings",
            conn,
            if_exists="replace",
            index=False
        )

    # Step 11: Save quality report
    report_path = db_path.parent / "quality_report.json"

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    return clean, report


# =========================================================
# TASK 2a: GET ALL LISTINGS USING INNER JOIN
# =========================================================

def query_all_listings(db_path):

    sql = """
        SELECT
            l.listing_id,
            l.title,
            a.area_name,
            a.zone,
            l.bedrooms,
            l.baths,
            l.sqft,
            l.price_crore,
            l.year_built

        FROM listings l

        INNER JOIN areas a
        ON l.area_id = a.area_id

        ORDER BY l.listing_id ASC
    """

    with sqlite3.connect(db_path) as conn:
        result = pd.read_sql_query(sql, conn)
        result["price_per_sqft"] = (
        result["price_crore"] * 10_000_000 / result["sqft"]
    )

    return result


# =========================================================
# TASK 2b: NEIGHBORHOOD SUMMARY USING GROUP BY + HAVING
# =========================================================

def query_area_summary(db_path, min_listings=1):

    sql = """
        SELECT
            a.area_name,
            a.zone,

            COUNT(l.listing_id) AS listing_count,

            ROUND(AVG(l.price_crore), 2)
                AS avg_price_crore,

            ROUND(AVG(l.sqft), 0)
                AS avg_sqft

        FROM listings l

        INNER JOIN areas a
        ON l.area_id = a.area_id

        GROUP BY a.area_name, a.zone

        HAVING COUNT(l.listing_id) >= ?

        ORDER BY avg_price_crore DESC
    """

    with sqlite3.connect(db_path) as conn:

        result = pd.read_sql_query(
            sql,
            conn,
            params=(min_listings,)
        )

    return result


# =========================================================
# TASK 2c: FIND NEIGHBORHOODS WITH ZERO LISTINGS
# =========================================================

def query_empty_areas(db_path):

    sql = """
        SELECT
            a.area_id,
            a.area_name,
            a.zone

        FROM areas a

        LEFT JOIN listings l
        ON a.area_id = l.area_id

        WHERE l.listing_id IS NULL

        ORDER BY a.area_name
    """

    with sqlite3.connect(db_path) as conn:
        result = pd.read_sql_query(sql, conn)

    return result


# =========================================================
# TASK 3: CLOSEST HOME MATCHER
# =========================================================

def find_similar_homes(
    listings_df,
    target_bedrooms,
    target_sqft,
    target_price_crore,
    top_n=5
):

    # Step 1: Convert required features into NumPy array
    raw_matrix = listings_df[
        MATCH_FEATURE_COLS
    ].to_numpy(dtype=np.float64)

    # Step 2: Calculate minimum and maximum values
    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)

    # Avoid division by zero
    safe_span = np.where(
        col_max - col_min == 0,
        1.0,
        col_max - col_min
    )

    # Step 3: Normalize house data
    norm_matrix = (
        raw_matrix - col_min
    ) / safe_span

    # Step 4: Normalize buyer's requirements
    target_raw = np.array([
        float(target_bedrooms),
        float(target_sqft),
        float(target_price_crore)
    ])

    target_norm = (
        target_raw - col_min
    ) / safe_span

    # Step 5: Calculate Euclidean distance
    distances = np.linalg.norm(
        norm_matrix - target_norm,
        axis=1
    )

    # Step 6: Convert distance into matching percentage
    max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))

    match_scores = np.round(
        np.maximum(0.0, 1.0 - distances / max_dist) * 100,
        1
    )

    # Step 7: Add matching percentage
    ranked = listings_df.copy()

    ranked["match_pct"] = match_scores

    # Step 8: Sort highest match first
    ranked = ranked.sort_values(
        "match_pct",
        ascending=False,
        kind="stable"
    )

    # Step 9: Return top matching houses
    return ranked.head(top_n).reset_index(drop=True)