"""Smoke tests for src/forecast.py. Run from project root: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import forecast  # noqa: E402


def _synthetic(n_days=200, n_skus=3, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days)
    rows = []
    for s in range(n_skus):
        base = 20 + 10 * s
        y = base + 5 * np.sin(2 * np.pi * np.arange(n_days) / 7) + rng.normal(0, 3, n_days)
        y = np.maximum(y, 0)
        ser = pd.Series(y)
        rows.append(
            pd.DataFrame(
                {
                    "sku_id": f"SKU{s:02d}",
                    "date": dates,
                    "units_sold": y,
                    "lag_1": ser.shift(1),
                    "lag_7": ser.shift(7),
                    "roll_mean_7": ser.shift(1).rolling(7).mean(),
                    "day_of_week": dates.dayofweek,
                    "is_weekend": (dates.dayofweek >= 5).astype(int),
                }
            )
        )
    return pd.concat(rows).dropna().sort_values(["date", "sku_id"]).reset_index(drop=True)


def test_folds_are_chronological_and_non_overlapping():
    df = _synthetic()
    folds = forecast.make_folds(df["date"])
    assert len(folds) == 3
    for f in folds:
        assert (f["test_end"] - f["test_start"]).days == forecast.TEST_DAYS - 1
    for a, b in zip(folds, folds[1:]):
        assert a["test_end"] < b["test_start"]
    assert folds[-1]["test_end"] == df["date"].max()


def test_pinball_loss_known_values():
    assert forecast.pinball_loss([10], [8], 0.8) == pytest.approx(1.6)
    assert forecast.pinball_loss([8], [10], 0.8) == pytest.approx(0.4)


def test_pipeline_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(forecast, "MODELS_DIR", tmp_path / "models")
    df = _synthetic()
    metrics, overall, oof = forecast.run_validation(df, save_models=True)

    assert len(metrics) == 3
    assert set(oof["fold"]) == {1, 2, 3}
    assert len(oof) == 3 * forecast.TEST_DAYS * 3  # folds * days * skus
    assert (oof["pred_p50"] <= oof["pred_p80"]).all()
    assert (oof["pred_p80"] <= oof["pred_p95"]).all()
    assert np.isfinite(oof[["pred_p50", "pred_p80", "pred_p95"]].to_numpy()).all()
    # Upper quantiles should cover more than the median does.
    assert overall["coverage_p95"] >= overall["coverage_p80"] >= 0.5 - 0.15
    assert (tmp_path / "models" / "p95_final.joblib").exists()


def test_predictions_roundtrip_sqlite(tmp_path):
    import sqlite3

    db = tmp_path / "t.db"
    oof = pd.DataFrame(
        {"sku_id": ["A"], "date": ["2024-01-01"], "actual_demand": [1.0],
         "pred_p50": [1.0], "pred_p80": [2.0], "pred_p95": [3.0],
         "baseline_lag_7": [1.0], "fold": [1]}
    )
    forecast.save_predictions(oof, db)
    with sqlite3.connect(db) as conn:
        out = pd.read_sql_query("SELECT * FROM forecast_predictions", conn)
    assert list(out.columns) == ["sku_id", "date", "actual_demand",
                                 "pred_p50", "pred_p80", "pred_p95", "fold"]