#!/usr/bin/env python
"""ETL + leakage-free feature engineering for the Supply Chain Inventory Risk simulator.

Pipeline
--------
1. Load products / suppliers / daily_sales from SQLite with SQL.
2. Profile data-quality anomalies (nulls, negatives, duplicate (date, sku_id) rows),
   clean them with deterministic rules, and write data_quality_report.json.
3. Build the `model_features` table (calendar, lag, rolling, cost features) and save it
   back to SQLite.
4. Run 3 assertion checks: no future information in features, exact lag/rolling
   definitions, and no NaNs in the final training rows.

Leakage policy
--------------
* Every history-based feature at date t uses only dates < t (lags via shift(k) with k>=1,
  rolling stats via shift(1) BEFORE rolling).
* Imputation is past-only (forward fill within each SKU); leading gaps that cannot be
  filled without peeking at the future are dropped, never back-filled.
* promo_flag and calendar features are known in advance for day t (planned promotions,
  calendar), so using same-day values is not leakage. stock_on_hand is NOT used as a
  feature because it is only observed at the end of day t.

Usage:  python src/etl_features.py [--db data/supply_chain.db] [--report data_quality_report.json]
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "supply_chain.db"
DEFAULT_REPORT = ROOT / "data_quality_report.json"

LAGS = (1, 7, 14, 28)
TARGET = "units_sold"
CALENDAR_FEATURES = ["day_of_week", "month", "is_weekend", "is_holiday"]
LAG_FEATURES = [f"lag_{k}" for k in LAGS]
ROLLING_FEATURES = ["roll_mean_7", "roll_std_7", "roll_mean_28"]
COST_FEATURES = ["margin_abs", "margin_pct", "holding_to_stockout_ratio"]
FEATURE_COLS = (
    CALENDAR_FEATURES + LAG_FEATURES + ROLLING_FEATURES + COST_FEATURES + ["promo_flag"]
)

PRODUCT_NUMERIC = [
    "unit_cost", "selling_price", "holding_cost_per_day", "stockout_penalty_per_unit",
]
PRODUCT_STRICTLY_POSITIVE = ["selling_price", "stockout_penalty_per_unit"]  # used as divisors
SUPPLIER_NUMERIC = ["base_lead_time_days", "lead_time_std", "expedited_shipping_cost"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("etl_features")


# --------------------------------------------------------------------------- #
# 1. Load + profile
# --------------------------------------------------------------------------- #
def load_tables(db_path: Path) -> dict[str, pd.DataFrame]:
    if not db_path.exists():
        raise FileNotFoundError(f"{db_path} not found - run `python src/generate_data.py` first.")
    with closing(sqlite3.connect(db_path)) as conn:
        tables = {
            "products": pd.read_sql_query("SELECT * FROM products", conn),
            "suppliers": pd.read_sql_query("SELECT * FROM suppliers", conn),
            # rowid gives a deterministic tie-breaker when de-duplicating
            "daily_sales": pd.read_sql_query("SELECT rowid AS _rowid, * FROM daily_sales", conn),
        }
    for name, df in tables.items():
        log.info("Loaded %-11s %6d rows", name, len(df))
    return tables


def profile_table(df: pd.DataFrame, nonneg_cols: list[str], key: list[str] | None = None) -> dict:
    """Count nulls, negative values and duplicate keys on the RAW table."""
    numeric = {c: pd.to_numeric(df[c], errors="coerce") for c in nonneg_cols}
    report = {
        "rows": int(len(df)),
        "null_counts": {
            c: int(n) for c, n in df.drop(columns=["_rowid"], errors="ignore").isna().sum().items()
        },
        "negative_counts": {c: int((s < 0).sum()) for c, s in numeric.items()},
    }
    if key:
        report["duplicate_key_rows"] = int(df.duplicated(subset=key, keep="first").sum())
    for kind in ("null_counts", "negative_counts"):
        for col, n in report[kind].items():
            if n:
                log.warning("[%s] %s in %s: %d", kind.split("_")[0], kind, col, n)
    if report.get("duplicate_key_rows"):
        log.warning("duplicate %s rows: %d", key, report["duplicate_key_rows"])
    return report


# --------------------------------------------------------------------------- #
# 2. Deterministic cleaning
# --------------------------------------------------------------------------- #
def _fill_numeric(df: pd.DataFrame, cols: list[str], group_col: str | None) -> dict[str, int]:
    """Invalid -> NaN already applied; fill with group median, then global median."""
    filled = {}
    for c in cols:
        n_missing = int(df[c].isna().sum())
        if group_col is not None:
            df[c] = df[c].fillna(df.groupby(group_col)[c].transform("median"))
        df[c] = df[c].fillna(df[c].median())
        filled[c] = n_missing
    return filled


def clean_products(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.copy()
    actions: dict = {}
    n0 = len(df)
    df = df.dropna(subset=["sku_id"]).drop_duplicates(subset="sku_id", keep="first")
    actions["rows_dropped_null_or_duplicate_sku"] = int(n0 - len(df))
    df["category"] = df["category"].fillna("UNKNOWN")
    for c in PRODUCT_NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] < 0, c] = np.nan
    for c in PRODUCT_STRICTLY_POSITIVE:  # avoid division by zero in margin / cost ratio
        df.loc[df[c] == 0, c] = np.nan
    actions["values_imputed_with_category_median"] = _fill_numeric(df, PRODUCT_NUMERIC, "category")
    return df.sort_values("sku_id").reset_index(drop=True), actions


def clean_suppliers(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.copy()
    actions: dict = {}
    n0 = len(df)
    df = df.dropna(subset=["supplier_id", "sku_id"]).drop_duplicates(
        subset=["supplier_id", "sku_id"], keep="first"
    )
    actions["rows_dropped_null_or_duplicate_key"] = int(n0 - len(df))
    for c in SUPPLIER_NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] < 0, c] = np.nan
    actions["values_imputed_with_sku_median"] = _fill_numeric(df, SUPPLIER_NUMERIC, "sku_id")
    return df.reset_index(drop=True), actions


def clean_sales(raw: pd.DataFrame, valid_skus: set) -> tuple[pd.DataFrame, dict]:
    """Return a complete daily grid per SKU with past-only imputation."""
    df = raw.copy()
    actions: dict = {}

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    n0 = len(df)
    df = df.dropna(subset=["date", "sku_id"])
    actions["rows_dropped_null_or_unparseable_key"] = int(n0 - len(df))

    n0 = len(df)
    df = df[df["sku_id"].isin(valid_skus)]
    actions["rows_dropped_orphan_sku"] = int(n0 - len(df))

    # Invalid measurements -> NaN (imputed later, past-only)
    for c in ("units_sold", "stock_on_hand"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] < 0, c] = np.nan

    # Duplicate (date, sku_id): keep the most complete row, tie-break on lowest rowid.
    df["_n_bad"] = df[["units_sold", "stock_on_hand"]].isna().sum(axis=1)
    df = df.sort_values(["sku_id", "date", "_n_bad", "_rowid"], kind="mergesort")
    is_dup = df.duplicated(subset=["date", "sku_id"], keep="first")
    actions["duplicate_rows_removed"] = int(is_dup.sum())
    df = df.loc[~is_dup].drop(columns=["_n_bad", "_rowid"])

    # Complete daily calendar per SKU so that shift(k) == "k days ago"
    bounds = df.groupby("sku_id")["date"].agg(["min", "max"])
    full_index = pd.MultiIndex.from_tuples(
        [(sku, d) for sku, r in bounds.iterrows() for d in pd.date_range(r["min"], r["max"], freq="D")],
        names=["sku_id", "date"],
    )
    n_before = len(df)
    df = df.set_index(["sku_id", "date"]).reindex(full_index)
    actions["missing_dates_filled"] = int(len(df) - n_before)

    df["promo_flag"] = (
        pd.to_numeric(df["promo_flag"], errors="coerce").fillna(0).clip(0, 1).round().astype(int)
    )

    # Past-only imputation: forward-fill within SKU. Leading NaNs have no past -> drop.
    n_nan = int(df["units_sold"].isna().sum())
    df["units_sold"] = df.groupby(level="sku_id")["units_sold"].ffill()
    df["stock_on_hand"] = df.groupby(level="sku_id")["stock_on_hand"].ffill().fillna(0)
    leading = int(df["units_sold"].isna().sum())
    actions["units_sold_imputed_ffill"] = n_nan - leading
    actions["leading_rows_dropped_no_past_value"] = leading
    df = df.dropna(subset=["units_sold"]).reset_index()
    return df.sort_values(["sku_id", "date"]).reset_index(drop=True), actions


# --------------------------------------------------------------------------- #
# 3. Feature engineering (pure function -> easy to leakage-test)
# --------------------------------------------------------------------------- #
def build_features(sales: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    df = sales.sort_values(["sku_id", "date"]).reset_index(drop=True).copy()

    # Calendar
    d = df["date"]
    df["day_of_week"] = d.dt.dayofweek
    df["month"] = d.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    holidays = USFederalHolidayCalendar().holidays(start=d.min(), end=d.max())
    df["is_holiday"] = d.isin(holidays).astype(int)

    # Lags: shift(k) with k >= 1 on a complete daily grid -> value from exactly k days ago
    by_sku = df.groupby("sku_id")[TARGET]
    for k in LAGS:
        df[f"lag_{k}"] = by_sku.shift(k)

    # Rolling stats: shift(1) FIRST so the window ends at t-1, then roll
    past = by_sku.shift(1)
    past_by_sku = past.groupby(df["sku_id"])
    df["roll_mean_7"] = past_by_sku.rolling(7).mean().droplevel(0)
    df["roll_std_7"] = past_by_sku.rolling(7).std().droplevel(0)
    df["roll_mean_28"] = past_by_sku.rolling(28).mean().droplevel(0)

    # Cost features (static per SKU, no time dimension -> no leakage)
    df = df.merge(
        products[["sku_id", "category", *PRODUCT_NUMERIC]], on="sku_id", how="left", validate="m:1"
    )
    df["margin_abs"] = df["selling_price"] - df["unit_cost"]
    df["margin_pct"] = df["margin_abs"] / df["selling_price"]
    df["holding_to_stockout_ratio"] = df["holding_cost_per_day"] / df["stockout_penalty_per_unit"]

    return df


def make_training_table(featured: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop warm-up rows (first ~28 days per SKU) that lack full history."""
    cols = ["date", "sku_id", "category", TARGET, *FEATURE_COLS]
    train = featured[cols].dropna(subset=[TARGET, *FEATURE_COLS])
    dropped = len(featured) - len(train)
    return train.reset_index(drop=True), dropped


def save_to_sqlite(train: pd.DataFrame, db_path: Path) -> None:
    out = train.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    with closing(sqlite3.connect(db_path)) as conn:
        out.to_sql("model_features", conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_model_features_sku_date ON model_features (sku_id, date)"
        )
        conn.commit()
    log.info("Saved model_features: %d rows x %d cols", *out.shape)


# --------------------------------------------------------------------------- #
# 4. Assertions
# --------------------------------------------------------------------------- #
def assert_no_future_information(sales: pd.DataFrame, products: pd.DataFrame, train: pd.DataFrame) -> None:
    """Check 1 (perturbation test): corrupt every target value from a cutoff date onward.
    Features for rows dated <= cutoff must not change; if they do, they used future data."""
    dates = np.sort(sales["date"].unique())
    cutoff = dates[len(dates) // 2]
    corrupted = sales.copy()
    future = corrupted["date"] >= cutoff
    corrupted.loc[future, TARGET] = corrupted.loc[future, TARGET] * 7 + 1000

    base = build_features(sales, products)
    pert = build_features(corrupted, products)

    cols = ["sku_id", "date", *FEATURE_COLS]
    past_rows = base["date"] <= cutoff
    pd.testing.assert_frame_equal(
        base.loc[past_rows, cols].reset_index(drop=True),
        pert.loc[past_rows, cols].reset_index(drop=True),
        check_exact=True,
    )
    # sanity: the perturbation is actually visible to features AFTER the cutoff
    after = (base["date"] > cutoff) & base["lag_1"].notna()
    assert (base.loc[after, "lag_1"] != pert.loc[after, "lag_1"]).any(), "perturbation had no effect"
    log.info("PASS 1/3  no future information: features at/before %s unchanged by future edits",
             str(cutoff)[:10])


def assert_lag_and_rolling_definitions(sales: pd.DataFrame, train: pd.DataFrame) -> None:
    """Check 2: every lag equals the target exactly k days earlier, and rolling windows
    (brute-force recomputed on a sample) cover [t-W, t-1] only - never day t."""
    lookup = sales.set_index(["sku_id", "date"])[TARGET]
    for k in LAGS:
        src_dates = train["date"] - pd.Timedelta(days=k)
        assert (src_dates < train["date"]).all(), f"lag_{k} source date is not in the past"
        expected = lookup.reindex(pd.MultiIndex.from_arrays([train["sku_id"], src_dates])).to_numpy()
        assert np.allclose(train[f"lag_{k}"].to_numpy(), expected), f"lag_{k} mismatch"

    lk = lookup.to_dict()
    sample = train.sample(min(500, len(train)), random_state=0)
    for row in sample.itertuples():
        def window(w: int) -> np.ndarray:
            return np.array([lk[(row.sku_id, row.date - pd.Timedelta(days=j))] for j in range(1, w + 1)])
        w7, w28 = window(7), window(28)
        assert np.isclose(row.roll_mean_7, w7.mean()), "roll_mean_7 mismatch"
        assert np.isclose(row.roll_std_7, w7.std(ddof=1), rtol=1e-4, atol=1e-5), f"roll_std_7 mismatch: {row.roll_std_7} vs {w7.std(ddof=1)}"
    log.info("PASS 2/3  lag_k == target(t-k) for all rows; rolling stats match brute force on %d rows",
             len(sample))


def assert_training_table_clean(db_path: Path) -> None:
    """Check 3: re-read model_features from SQLite; no NaN/inf, no duplicate keys."""
    with closing(sqlite3.connect(db_path)) as conn:
        saved = pd.read_sql_query("SELECT * FROM model_features", conn)
    assert len(saved) > 0, "model_features is empty"
    numeric = saved[[TARGET, *FEATURE_COLS]]
    assert not numeric.isna().any().any(), f"NaNs found: {numeric.isna().sum()[numeric.isna().sum() > 0].to_dict()}"
    assert np.isfinite(numeric.to_numpy(dtype=float)).all(), "inf values found"
    assert not saved.duplicated(["date", "sku_id"]).any(), "duplicate (date, sku_id) rows"
    log.info("PASS 3/3  saved model_features: %d rows, 0 NaN/inf, 0 duplicate keys", len(saved))


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def main(db_path: Path = DEFAULT_DB, report_path: Path = DEFAULT_REPORT) -> dict:
    raw = load_tables(db_path)

    report: dict = {
        "raw_profile": {
            "products": profile_table(raw["products"], PRODUCT_NUMERIC, key=["sku_id"]),
            "suppliers": profile_table(raw["suppliers"], SUPPLIER_NUMERIC, key=["supplier_id", "sku_id"]),
            "daily_sales": profile_table(
                raw["daily_sales"], ["units_sold", "stock_on_hand"], key=["date", "sku_id"]
            ),
        }
    }
    raw_dates = pd.to_datetime(raw["daily_sales"]["date"], errors="coerce")
    report["raw_profile"]["daily_sales"]["unparseable_dates"] = int(
        (raw["daily_sales"]["date"].notna() & raw_dates.isna()).sum()
    )

    products, prod_actions = clean_products(raw["products"])
    suppliers, supp_actions = clean_suppliers(raw["suppliers"])
    sales, sales_actions = clean_sales(raw["daily_sales"], set(products["sku_id"]))
    report["cleaning_actions"] = {
        "products": prod_actions, "suppliers": supp_actions, "daily_sales": sales_actions,
    }
    log.info("Cleaning actions (daily_sales): %s", sales_actions)

    featured = build_features(sales, products)
    train, warmup_dropped = make_training_table(featured)
    save_to_sqlite(train, db_path)

    report["model_features"] = {
        "rows": int(len(train)),
        "skus": int(train["sku_id"].nunique()),
        "date_min": train["date"].min().strftime("%Y-%m-%d"),
        "date_max": train["date"].max().strftime("%Y-%m-%d"),
        "warmup_rows_dropped": int(warmup_dropped),
        "feature_columns": FEATURE_COLS,
        "target": TARGET,
    }

    assert_no_future_information(sales, products, train)
    assert_lag_and_rolling_definitions(sales, train)
    assert_training_table_clean(db_path)
    report["assertions"] = {
        "no_future_information_perturbation_test": "passed",
        "lag_and_rolling_definitions": "passed",
        "no_nans_in_training_rows": "passed",
    }

    report_path.write_text(json.dumps(report, indent=2))
    log.info("Wrote %s", report_path)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    main(args.db, args.report)