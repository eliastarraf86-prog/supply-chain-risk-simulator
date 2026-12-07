"""Demand forecasting: Seasonal Naive baseline vs. quantile GBMs (P50/P80/P95).

Run from the project root:  python src/forecast.py

Validation: rolling-origin (expanding window), 3 chronological folds, each with a
30-day test window. Training rows for a fold are strictly earlier than the first
test date, so no future information is used.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from lightgbm import LGBMRegressor

    HAS_LGBM = True
except Exception:  # pragma: no cover - fallback when lightgbm is unavailable
    from sklearn.ensemble import GradientBoostingRegressor

    HAS_LGBM = False

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "supply_chain.db"
MODELS_DIR = ROOT / "models"
LOG_PATH = ROOT / "data" / "forecast.log"

TARGET = "units_sold"
QUANTILES = {"p50": 0.50, "p80": 0.80, "p95": 0.95}
N_FOLDS = 3
TEST_DAYS = 30
BASELINE_COL = "lag_7"

# Columns that are never model inputs.
NON_FEATURES = {TARGET, "date", "sku_id"}

logger = logging.getLogger("forecast")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_features(db_path: Path = DB_PATH) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM model_features", conn)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["date", "sku_id"]).reset_index(drop=True)


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Numeric columns excluding target/keys. sku_id is encoded separately."""
    cols = [
        c
        for c in df.columns
        if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(df[c])
    ]
    return cols


def add_sku_code(df: pd.DataFrame) -> pd.DataFrame:
    """Stable integer code for sku_id so the model can learn SKU-level effects."""
    df = df.copy()
    codes = {s: i for i, s in enumerate(sorted(df["sku_id"].astype(str).unique()))}
    df["sku_code"] = df["sku_id"].astype(str).map(codes).astype(int)
    return df


def make_folds(
    dates: pd.Series, n_folds: int = N_FOLDS, test_days: int = TEST_DAYS
) -> list[dict]:
    """Chronological expanding-window folds, the last fold ending at the last date.

    Fold k test window: [start_k, start_k + test_days). Train: date < start_k.
    """
    unique_dates = np.sort(dates.unique())
    if len(unique_dates) < n_folds * test_days + 1:
        raise ValueError("Not enough distinct dates for the requested folds.")
    folds = []
    for k in range(n_folds):
        end_idx = len(unique_dates) - (n_folds - 1 - k) * test_days
        start_idx = end_idx - test_days
        folds.append(
            {
                "fold": k + 1,
                "test_start": pd.Timestamp(unique_dates[start_idx]),
                "test_end": pd.Timestamp(unique_dates[end_idx - 1]),
            }
        )
    return folds


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def pinball_loss(y, p, q: float) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    diff = y - p
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def coverage(y, p) -> float:
    return float(np.mean(np.asarray(y) <= np.asarray(p)))


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def make_model(alpha: float, seed: int = 42):
    if HAS_LGBM:
        return LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
        )
    return GradientBoostingRegressor(
        loss="quantile",
        alpha=alpha,
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        random_state=seed,
    )


def fit_quantile_models(X_train, y_train) -> dict:
    return {name: make_model(q).fit(X_train, y_train) for name, q in QUANTILES.items()}


def predict_quantiles(models: dict, X) -> pd.DataFrame:
    preds = pd.DataFrame({n: np.maximum(m.predict(X), 0.0) for n, m in models.items()})
    # Enforce monotone quantiles (P50 <= P80 <= P95) to prevent crossing.
    preds["p80"] = np.maximum(preds["p80"], preds["p50"])
    preds["p95"] = np.maximum(preds["p95"], preds["p80"])
    return preds


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_validation(df: pd.DataFrame, save_models: bool = True):
    df = add_sku_code(df)
    feature_cols = get_feature_cols(df) + (["sku_code"] if "sku_code" not in get_feature_cols(df) else [])
    feature_cols = list(dict.fromkeys(feature_cols))
    if BASELINE_COL not in df.columns:
        raise KeyError(f"Baseline column '{BASELINE_COL}' missing from model_features")

    folds = make_folds(df["date"])
    fold_metrics, oof_frames = [], []

    for f in folds:
        train = df[df["date"] < f["test_start"]]
        test = df[(df["date"] >= f["test_start"]) & (df["date"] <= f["test_end"])]
        assert train["date"].max() < test["date"].min(), "temporal leakage detected"

        models = fit_quantile_models(train[feature_cols], train[TARGET])
        preds = predict_quantiles(models, test[feature_cols])

        y = test[TARGET].to_numpy()
        base = test[BASELINE_COL].to_numpy()
        p50 = preds["p50"].to_numpy()

        m = {
            "fold": f["fold"],
            "test_start": str(f["test_start"].date()),
            "test_end": str(f["test_end"].date()),
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "baseline_mae": mae(y, base),
            "baseline_rmse": rmse(y, base),
            "model_mae": mae(y, p50),
            "model_rmse": rmse(y, p50),
            "pinball_p50": pinball_loss(y, preds["p50"], 0.50),
            "pinball_p80": pinball_loss(y, preds["p80"], 0.80),
            "pinball_p95": pinball_loss(y, preds["p95"], 0.95),
            "baseline_pinball_p50": pinball_loss(y, base, 0.50),
            "coverage_p80": coverage(y, preds["p80"]),
            "coverage_p95": coverage(y, preds["p95"]),
        }
        fold_metrics.append(m)
        log_fold(m)

        oof_frames.append(
            pd.DataFrame(
                {
                    "sku_id": test["sku_id"].to_numpy(),
                    "date": test["date"].dt.strftime("%Y-%m-%d").to_numpy(),
                    "actual_demand": y,
                    "pred_p50": preds["p50"].to_numpy(),
                    "pred_p80": preds["p80"].to_numpy(),
                    "pred_p95": preds["p95"].to_numpy(),
                    "baseline_lag_7": base,
                    "fold": f["fold"],
                }
            )
        )

        if save_models:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            for name, model in models.items():
                joblib.dump(model, MODELS_DIR / f"{name}_fold{f['fold']}.joblib")

    oof = pd.concat(oof_frames, ignore_index=True)
    overall = overall_metrics(oof)
    log_overall(overall)

    if save_models:
        # Final models: trained on all data up to the end of the last test window,
        # i.e. everything available, for downstream use in the simulator.
        final = fit_quantile_models(df[feature_cols], df[TARGET])
        for name, model in final.items():
            joblib.dump(model, MODELS_DIR / f"{name}_final.joblib")
        (MODELS_DIR / "feature_cols.json").write_text(json.dumps(feature_cols))

    return pd.DataFrame(fold_metrics), overall, oof


def overall_metrics(oof: pd.DataFrame) -> dict:
    y = oof["actual_demand"]
    return {
        "baseline_mae": mae(y, oof["baseline_lag_7"]),
        "baseline_rmse": rmse(y, oof["baseline_lag_7"]),
        "model_mae": mae(y, oof["pred_p50"]),
        "model_rmse": rmse(y, oof["pred_p50"]),
        "pinball_p50": pinball_loss(y, oof["pred_p50"], 0.50),
        "pinball_p80": pinball_loss(y, oof["pred_p80"], 0.80),
        "pinball_p95": pinball_loss(y, oof["pred_p95"], 0.95),
        "baseline_pinball_p50": pinball_loss(y, oof["baseline_lag_7"], 0.50),
        "coverage_p80": coverage(y, oof["pred_p80"]),
        "coverage_p95": coverage(y, oof["pred_p95"]),
    }


def save_predictions(oof: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    cols = ["sku_id", "date", "actual_demand", "pred_p50", "pred_p80", "pred_p95", "fold"]
    with sqlite3.connect(db_path) as conn:
        oof[cols].to_sql("forecast_predictions", conn, if_exists="replace", index=False)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def setup_logging(log_path: Path = LOG_PATH) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s")
    for h in (logging.StreamHandler(), logging.FileHandler(log_path, mode="w")):
        h.setFormatter(fmt)
        logger.addHandler(h)


def log_fold(m: dict) -> None:
    logger.info(
        "Fold %d [%s -> %s] train=%d test=%d\n"
        "  MAE   baseline(lag_7)=%.3f  model(P50)=%.3f\n"
        "  RMSE  baseline(lag_7)=%.3f  model(P50)=%.3f\n"
        "  Pinball P50=%.3f  P80=%.3f  P95=%.3f  (baseline P50=%.3f)\n"
        "  Coverage P80=%.1f%%  P95=%.1f%%",
        m["fold"], m["test_start"], m["test_end"], m["n_train"], m["n_test"],
        m["baseline_mae"], m["model_mae"], m["baseline_rmse"], m["model_rmse"],
        m["pinball_p50"], m["pinball_p80"], m["pinball_p95"], m["baseline_pinball_p50"],
        100 * m["coverage_p80"], 100 * m["coverage_p95"],
    )


def log_overall(o: dict) -> None:
    imp = 100 * (1 - o["model_mae"] / o["baseline_mae"]) if o["baseline_mae"] else float("nan")
    logger.info(
        "OVERALL (out-of-fold)\n"
        "  MAE   baseline(lag_7)=%.3f  model(P50)=%.3f  (%.1f%% better)\n"
        "  RMSE  baseline(lag_7)=%.3f  model(P50)=%.3f\n"
        "  Pinball P50=%.3f  P80=%.3f  P95=%.3f  (baseline P50=%.3f)\n"
        "  Coverage P80=%.1f%% (target 80)  P95=%.1f%% (target 95)",
        o["baseline_mae"], o["model_mae"], imp, o["baseline_rmse"], o["model_rmse"],
        o["pinball_p50"], o["pinball_p80"], o["pinball_p95"], o["baseline_pinball_p50"],
        100 * o["coverage_p80"], 100 * o["coverage_p95"],
    )


def main() -> None:
    setup_logging()
    logger.info("Model backend: %s", "LightGBM" if HAS_LGBM else "sklearn GradientBoosting")
    df = load_features()
    logger.info("Loaded model_features: %d rows, %s -> %s",
                len(df), df["date"].min().date(), df["date"].max().date())
    _, _, oof = run_validation(df)
    save_predictions(oof)
    logger.info("Saved %d rows to forecast_predictions and models to %s", len(oof), MODELS_DIR)


if __name__ == "__main__":
    main()