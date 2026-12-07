"""
In-memory pipeline for the "Upload Your Own Data" mode of the Streamlit app.

Everything here works on pandas DataFrames only. Nothing touches
data/supply_chain.db or data/simulation_results.csv, so the repo's
pre-built demo artefacts can never be overwritten by a visitor's upload.

Stages
------
1. standardize_upload   - apply column mapping, fill optional columns with defaults, clean
2. check_history        - every SKU needs >= MIN_HISTORY_DAYS of history
3. build_features       - leakage-free calendar / lag / rolling features (mirrors etl_features.py)
4. train_quantile_forecasts - P50 / P80 / P95 GradientBoosting quantile models
5. run_simulation       - Monte Carlo cost simulation for 3 inventory policies
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.ensemble import GradientBoostingRegressor

MIN_HISTORY_DAYS = 45

REQUIRED_COLUMNS = ["date", "sku_id", "units_sold"]
OPTIONAL_COLUMNS = [
    "promo_flag",
    "unit_cost",
    "selling_price",
    "holding_cost_per_day",
    "stockout_penalty_per_unit",
    "base_lead_time_days",
    "lead_time_std",
]
SCHEMA_COLUMNS = REQUIRED_COLUMNS[:1] + ["sku_id", "units_sold"] + OPTIONAL_COLUMNS

# Used when the user's CSV does not provide an optional column.
OPTIONAL_DEFAULTS = {
    "promo_flag": 0,
    "unit_cost": 10.0,
    "selling_price": 15.0,
    "holding_cost_per_day": 0.20,         # ~2% of unit cost per day
    "stockout_penalty_per_unit": 10.0,    # lost margin + goodwill
    "base_lead_time_days": 7,
    "lead_time_std": 2.0,
}

POLICY_NAIVE = "Naive (7-day avg)"
POLICY_P50 = "P50 + Static Buffer"
POLICY_RISK = "Risk-Adjusted Quantile"
POLICIES = [POLICY_NAIVE, POLICY_P50, POLICY_RISK]

MIN_SIM_DAYS = 30            # minimum simulated horizon per SKU
EXPEDITE_PREMIUM = 0.15      # expedited shipping = 15% of unit cost per unit moved
DISRUPTION_PROB = 0.05       # chance an order suffers a supplier disruption


# --------------------------------------------------------------------------- #
# 1. Template + standardisation
# --------------------------------------------------------------------------- #
def sample_template_df(n_skus: int = 2, n_days: int = 60, seed: int = 7) -> pd.DataFrame:
    """A small, valid, runnable example showing the exact expected columns."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    rows = []
    for i in range(n_skus):
        sku = f"SKU_{i + 1:03d}"
        base = 30 + 15 * i
        cost = round(8 + 4 * i, 2)
        for d in dates:
            promo = int(rng.random() < 0.1)
            weekly = 1.25 if d.dayofweek >= 5 else 1.0
            units = max(0, int(rng.poisson(base * weekly * (1.4 if promo else 1.0))))
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "sku_id": sku,
                "units_sold": units,
                "promo_flag": promo,
                "unit_cost": cost,
                "selling_price": round(cost * 1.6, 2),
                "holding_cost_per_day": round(cost * 0.02, 3),
                "stockout_penalty_per_unit": round(cost * 0.8, 2),
                "base_lead_time_days": 5 + 2 * i,
                "lead_time_std": 1.5 + 0.5 * i,
            })
    return pd.DataFrame(rows, columns=SCHEMA_COLUMNS)


def standardize_upload(raw: pd.DataFrame, mapping: dict[str, str | None]):
    """
    Apply the user's column mapping and return (clean_df, report).

    mapping: {schema_column: user_column_or_None}. date / sku_id / units_sold must be mapped.
    Optional columns mapped to None get OPTIONAL_DEFAULTS.
    """
    missing = [c for c in REQUIRED_COLUMNS if not mapping.get(c)]
    if missing:
        raise ValueError(f"Please map the required column(s): {', '.join(missing)}.")

    df = pd.DataFrame()
    for target in SCHEMA_COLUMNS:
        src = mapping.get(target)
        if src and src in raw.columns:
            df[target] = raw[src]
        elif target in OPTIONAL_DEFAULTS:
            df[target] = OPTIONAL_DEFAULTS[target]

    report = {"rows_uploaded": int(len(raw)), "defaults_used": [
        c for c in OPTIONAL_COLUMNS if not (mapping.get(c) and mapping[c] in raw.columns)
    ]}

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["sku_id"] = df["sku_id"].astype("string").str.strip()
    for c in ["units_sold"] + OPTIONAL_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Required fields: drop unusable rows
    before = len(df)
    df = df.dropna(subset=["date", "sku_id", "units_sold"])
    df = df[df["sku_id"] != ""]
    report["rows_dropped_missing_required"] = before - len(df)

    before = len(df)
    df = df[df["units_sold"] >= 0]
    report["rows_dropped_negative_units"] = before - len(df)

    # Optional fields: fill gaps with the column median (if any) else the default
    for c in OPTIONAL_COLUMNS:
        fallback = df[c].median() if df[c].notna().any() else OPTIONAL_DEFAULTS[c]
        df[c] = df[c].fillna(fallback)
    df["promo_flag"] = (df["promo_flag"] > 0).astype(int)
    df["base_lead_time_days"] = df["base_lead_time_days"].clip(lower=1)
    df["lead_time_std"] = df["lead_time_std"].clip(lower=0)

    # Duplicate (sku, date): sum units, keep the first of the attributes
    before = len(df)
    agg = {c: "first" for c in OPTIONAL_COLUMNS}
    agg["units_sold"] = "sum"
    agg["promo_flag"] = "max"
    df = df.groupby(["sku_id", "date"], as_index=False).agg(agg)
    report["duplicate_rows_merged"] = before - len(df)

    df["sku_id"] = df["sku_id"].astype(str)
    report["rows_clean"] = int(len(df))
    report["n_skus"] = int(df["sku_id"].nunique())
    return df[SCHEMA_COLUMNS].sort_values(["sku_id", "date"]).reset_index(drop=True), report


# --------------------------------------------------------------------------- #
# 2. History validation
# --------------------------------------------------------------------------- #
def check_history(df: pd.DataFrame, min_days: int = MIN_HISTORY_DAYS):
    """Return (ok_df, summary_df). summary has one row per SKU with days_of_history and ok flag."""
    span = df.groupby("sku_id")["date"].agg(first="min", last="max", observed="nunique")
    span["days_of_history"] = (span["last"] - span["first"]).dt.days + 1
    span["ok"] = span["days_of_history"] >= min_days
    summary = span.reset_index()
    ok_skus = summary.loc[summary["ok"], "sku_id"]
    return df[df["sku_id"].isin(ok_skus)].copy(), summary


# --------------------------------------------------------------------------- #
# 3. Feature engineering (leakage-free: lags / rolling stats use only past days)
# --------------------------------------------------------------------------- #
FEATURE_COLS = [
    "dow", "month", "dayofyear", "is_weekend", "is_holiday", "promo_flag",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "roll_mean_7", "roll_std_7", "roll_mean_28",
    "price_margin", "holding_to_stockout_ratio", "sku_code",
]


def build_features(df: pd.DataFrame):
    """
    Reindex each SKU to a continuous daily calendar (missing days = 0 units),
    then build the same style of features as src/etl_features.py.
    Returns (features_df, n_filled_days).
    """
    frames, filled = [], 0
    for sku, g in df.groupby("sku_id"):
        g = g.set_index("date").sort_index()
        full = pd.date_range(g.index.min(), g.index.max(), freq="D")
        filled += len(full) - len(g)
        g = g.reindex(full)
        g["units_sold"] = g["units_sold"].fillna(0)
        g["promo_flag"] = g["promo_flag"].fillna(0)
        g[OPTIONAL_COLUMNS[1:]] = g[OPTIONAL_COLUMNS[1:]].ffill().bfill()
        g["sku_id"] = sku
        g.index.name = "date"
        frames.append(g.reset_index())
    f = pd.concat(frames, ignore_index=True).sort_values(["sku_id", "date"])

    holidays = USFederalHolidayCalendar().holidays(f["date"].min(), f["date"].max())
    f["dow"] = f["date"].dt.dayofweek
    f["month"] = f["date"].dt.month
    f["dayofyear"] = f["date"].dt.dayofyear
    f["is_weekend"] = (f["dow"] >= 5).astype(int)
    f["is_holiday"] = f["date"].isin(holidays).astype(int)

    grp = f.groupby("sku_id")["units_sold"]
    for lag in (1, 7, 14, 28):
        f[f"lag_{lag}"] = grp.shift(lag)
    shifted = grp.shift(1)  # exclude today's value -> no leakage
    f["roll_mean_7"] = shifted.groupby(f["sku_id"]).transform(lambda s: s.rolling(7, min_periods=7).mean())
    f["roll_std_7"] = shifted.groupby(f["sku_id"]).transform(lambda s: s.rolling(7, min_periods=7).std())
    f["roll_mean_28"] = shifted.groupby(f["sku_id"]).transform(lambda s: s.rolling(28, min_periods=28).mean())

    f["price_margin"] = (f["selling_price"] - f["unit_cost"]) / f["selling_price"].replace(0, np.nan)
    f["holding_to_stockout_ratio"] = f["holding_cost_per_day"] / f["stockout_penalty_per_unit"].replace(0, np.nan)
    f["sku_code"] = f["sku_id"].astype("category").cat.codes
    f[["price_margin", "holding_to_stockout_ratio"]] = f[["price_margin", "holding_to_stockout_ratio"]].fillna(0)

    f = f.dropna(subset=["lag_28", "roll_mean_28", "roll_std_7"]).reset_index(drop=True)
    assert not np.isinf(f[FEATURE_COLS].select_dtypes("number").to_numpy()).any(), "inf in features"
    return f, filled


# --------------------------------------------------------------------------- #
# 4. Quantile forecasts
# --------------------------------------------------------------------------- #
def _choose_test_days(feat: pd.DataFrame) -> int:
    min_rows = feat.groupby("sku_id").size().min()
    return int(np.clip(round(0.3 * min_rows), 7, 30))


def train_quantile_forecasts(feat: pd.DataFrame, seed: int = 42, progress=None):
    """
    Train lightweight P50 / P80 / P95 GradientBoosting models on the early part of
    each SKU's history and predict the last `test_days` days (out-of-sample).
    Returns (forecast_df, info) with columns:
    sku_id, date, actual_demand, pred_p50, pred_p80, pred_p95, fold
    """
    test_days = _choose_test_days(feat)
    last_date = feat.groupby("sku_id")["date"].transform("max")
    is_test = feat["date"] > (last_date - pd.Timedelta(days=test_days))
    train, test = feat[~is_test], feat[is_test].copy()
    if len(train) < 10 or test.empty:
        raise ValueError("Not enough history to hold out a test window. Upload more days of data.")

    preds = {}
    for i, (name, alpha) in enumerate((("pred_p50", 0.5), ("pred_p80", 0.8), ("pred_p95", 0.95))):
        model = GradientBoostingRegressor(
            loss="quantile", alpha=alpha, n_estimators=120, max_depth=3,
            learning_rate=0.08, subsample=0.9, min_samples_leaf=3, random_state=seed,
        )
        model.fit(train[FEATURE_COLS], train["units_sold"])
        preds[name] = model.predict(test[FEATURE_COLS])
        if progress:
            progress((i + 1) / 3)

    out = test[["sku_id", "date", "units_sold"]].rename(columns={"units_sold": "actual_demand"}).copy()
    p50 = np.clip(preds["pred_p50"], 0, None)
    p80 = np.maximum(np.clip(preds["pred_p80"], 0, None), p50)   # no quantile crossing
    p95 = np.maximum(np.clip(preds["pred_p95"], 0, None), p80)
    out["pred_p50"], out["pred_p80"], out["pred_p95"] = p50, p80, p95
    out["fold"] = 1
    out = out.sort_values(["sku_id", "date"]).reset_index(drop=True)

    # Seasonal-naive (lag_7) MAE for context
    mae = float(np.abs(out["actual_demand"] - out["pred_p50"]).mean())
    naive_mae = float(np.abs(test["units_sold"].to_numpy() - test["lag_7"].to_numpy()).mean())
    coverage80 = float((out["actual_demand"] <= out["pred_p80"]).mean())
    coverage95 = float((out["actual_demand"] <= out["pred_p95"]).mean())
    info = {"test_days": test_days, "train_rows": int(len(train)), "test_rows": int(len(test)),
            "mae_p50": mae, "mae_seasonal_naive": naive_mae,
            "coverage_p80": coverage80, "coverage_p95": coverage95}
    return out, info


# --------------------------------------------------------------------------- #
# 5. Monte Carlo cost simulation
# --------------------------------------------------------------------------- #
def _interp_quantile(p50, p80, p95, q):
    """Forecast at service level q in [0.5, 0.95], linearly interpolated between P50/P80/P95."""
    q = float(np.clip(q, 0.5, 0.95))
    if q <= 0.8:
        w = (q - 0.5) / 0.3
        return p50 + w * (p80 - p50)
    w = (q - 0.8) / 0.15
    return p80 + w * (p95 - p80)


def _run_policy(demand, lt_draws, rop, up_to, init_stock, h, pen, unit_cost):
    """
    Vectorised over runs. demand/lt_draws: (N, H). rop/up_to: (H,) arrays.
    Orders are placed at end of day t and arrive at the start of day t+L.
    If a stockout happens while an order is in transit, the pipeline is expedited
    to arrive next day at EXPEDITE_PREMIUM * unit_cost per unit.
    """
    n, horizon = demand.shape
    inv = np.full(n, float(init_stock))
    on_order = np.zeros(n)
    arrivals = np.zeros((n, horizon + 80))
    hold = np.zeros(n)
    stock = np.zeros(n)
    exped = np.zeros(n)
    short_units = np.zeros(n)
    ok_days = np.zeros(n)

    for t in range(horizon):
        arr = arrivals[:, t]
        inv += arr
        on_order -= arr

        d = demand[:, t]
        sold = np.minimum(inv, d)
        short = d - sold
        inv -= sold

        hold += inv * h
        stock += short * pen
        short_units += short
        ok_days += (short <= 0)

        mask = (short > 0) & (on_order > 0) & (t + 1 < horizon)
        if mask.any():
            tot = arrivals[mask, t + 1:].sum(axis=1)
            arrivals[mask, t + 1:] = 0.0
            arrivals[mask, t + 1] = tot
            exped += mask * on_order * EXPEDITE_PREMIUM * unit_cost

        position = inv + on_order
        qty = np.where(position <= rop[t], np.maximum(up_to[t] - position, 0.0), 0.0)
        place = qty > 0
        if place.any():
            idx = np.nonzero(place)[0]
            land = np.minimum(t + lt_draws[idx, t], arrivals.shape[1] - 1).astype(int)
            np.add.at(arrivals, (idx, land), qty[idx])
            on_order[idx] += qty[idx]

    total = hold + stock + exped
    return {
        "holding_cost": hold, "stockout_cost": stock, "expedited_cost": exped,
        "total_cost": total, "fill_rate": 1 - short_units / np.maximum(demand.sum(axis=1), 1e-9),
        "in_stock_days_pct": ok_days / horizon,
    }


def run_simulation(
    forecast: pd.DataFrame,
    params: pd.DataFrame,
    hist: pd.DataFrame,
    n_runs: int = 300,
    disruption_mult: float = 1.0,
    buffer_pct: float = 0.20,
    seed: int = 42,
    progress=None,
):
    """
    Monte Carlo simulation over each SKU's out-of-sample forecast window.

    forecast : output of train_quantile_forecasts
    params   : one row per SKU with the cost / lead-time columns
    hist     : cleaned daily history (for the naive 7-day average)
    Demand per run = realised demand + Gaussian noise scaled to the SKU's forecast error.
    All three policies share identical random draws (same seed) for a fair comparison.
    """
    params = params.drop_duplicates("sku_id").set_index("sku_id")
    rows = []
    skus = forecast["sku_id"].unique()
    for k, sku in enumerate(skus):
        fc = forecast[forecast["sku_id"] == sku].sort_values("date")
        p = params.loc[sku]
        horizon = len(fc)
        rng = np.random.default_rng(seed + k)

        base_lt = float(p["base_lead_time_days"])
        lt_std = float(p["lead_time_std"]) * disruption_mult
        h, pen, cost = float(p["holding_cost_per_day"]), float(p["stockout_penalty_per_unit"]), float(p["unit_cost"])

        actual = fc["actual_demand"].to_numpy(float)
        p50, p80, p95 = (fc[c].to_numpy(float) for c in ("pred_p50", "pred_p80", "pred_p95"))
        # Short test windows are mostly decided by starting stock, so cycle the window
        # to give every policy at least MIN_SIM_DAYS days to reorder and receive stock.
        if horizon < MIN_SIM_DAYS:
            actual, p50, p80, p95 = (np.resize(a, MIN_SIM_DAYS) for a in (actual, p50, p80, p95))
            horizon = MIN_SIM_DAYS
        resid_sd = max(float(np.std(actual - p50)), 0.05 * max(actual.mean(), 1.0))

        demand = np.clip(np.round(actual[None, :] + rng.normal(0, resid_sd, (n_runs, horizon))), 0, None)

        lt = rng.normal(base_lt, lt_std, (n_runs, horizon))
        disrupted = rng.random((n_runs, horizon)) < min(DISRUPTION_PROB * disruption_mult, 0.9)
        lt = lt + disrupted * rng.uniform(3, 10, (n_runs, horizon)) * disruption_mult
        lt = np.clip(np.round(lt), 1, 60)

        cover = base_lt + lt_std                      # days of demand the policy must cover
        review = 7.0

        # Naive: trailing 7-day average from history up to the start of the window
        start = fc["date"].min()
        past = hist[(hist["sku_id"] == sku) & (hist["date"] < start)].sort_values("date")["units_sold"]
        naive_rate = float(past.tail(7).mean()) if len(past) else float(actual.mean())
        naive_rop = np.full(horizon, naive_rate * base_lt)
        naive_up = naive_rop + naive_rate * review

        # P50 + static buffer
        p50_rop = p50 * base_lt * (1 + buffer_pct)
        p50_up = p50_rop + p50 * review

        # Risk-adjusted: critical ratio from penalty vs holding drives the service quantile
        cr = pen / (pen + h * max(base_lt, 1.0))
        rate_q = _interp_quantile(p50, p80, p95, cr)
        risk_rop = rate_q * cover
        risk_up = risk_rop + rate_q * review

        init_stock = float(np.mean(actual)) * base_lt

        for name, rop, up in ((POLICY_NAIVE, naive_rop, naive_up), (POLICY_P50, p50_rop, p50_up),
                              (POLICY_RISK, risk_rop, risk_up)):
            res = _run_policy(demand, lt, rop, up, init_stock, h, pen, cost)
            rows.append({
                "sku_id": sku, "category": "Uploaded", "policy": name,
                "holding_cost": res["holding_cost"].mean(),
                "stockout_cost": res["stockout_cost"].mean(),
                "expedited_cost": res["expedited_cost"].mean(),
                "total_cost": res["total_cost"].mean(),
                "p95_total_cost": float(np.percentile(res["total_cost"], 95)),
                "fill_rate": res["fill_rate"].mean(),
                "in_stock_days_pct": res["in_stock_days_pct"].mean(),
            })
        if progress:
            progress((k + 1) / len(skus))
    return pd.DataFrame(rows)


def run_full_pipeline(clean: pd.DataFrame, n_runs=300, disruption_mult=1.0, buffer_pct=0.20, progress=None):
    """Convenience wrapper: features -> forecasts -> simulation. Returns (forecast, results, info)."""
    feat, filled = build_features(clean)
    if feat.empty:
        raise ValueError("No rows left after building 28-day features. Upload more history per SKU.")
    forecast, info = train_quantile_forecasts(feat, progress=(lambda x: progress(0.1 + 0.4 * x)) if progress else None)
    info["filled_missing_days"] = filled
    params = clean.groupby("sku_id")[OPTIONAL_COLUMNS[1:]].last().reset_index()
    results = run_simulation(
        forecast, params, clean, n_runs=n_runs, disruption_mult=disruption_mult, buffer_pct=buffer_pct,
        progress=(lambda x: progress(0.5 + 0.5 * x)) if progress else None,
    )
    return forecast, results, info


def combine_for_download(forecast: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Stack forecasts and simulation summaries into one CSV, tagged by result_type."""
    f = forecast.copy()
    f.insert(0, "result_type", "forecast")
    r = results.copy()
    r.insert(0, "result_type", "simulation")
    return pd.concat([f, r], ignore_index=True, sort=False)