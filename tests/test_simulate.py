"""Tests for src/simulate.py - run with `python -m pytest` from the project root."""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import simulate as sim  # noqa: E402

FAST = dict(n_runs=60, seed=7)


# --------------------------------------------------------------------------- #
# Synthetic database mirroring the real schema
# --------------------------------------------------------------------------- #
def make_db(path: Path, n_folds: int = 2, horizon: int = 30) -> Path:
    rng = np.random.RandomState(0)
    rows = []
    start = pd.Timestamp("2024-01-01")
    skus = ["SKU_A", "SKU_B", "SKU_C"]
    for s_i, sku in enumerate(skus):
        level, sd = 20 + 10 * s_i, 5 + 2 * s_i
        for d in range(n_folds * horizon):
            actual = max(0.0, rng.normal(level, sd))
            rows.append({
                "sku_id": sku, "date": (start + pd.Timedelta(days=d)).strftime("%Y-%m-%d"),
                "actual_demand": actual, "pred_p50": level,
                "pred_p80": level + 0.84 * sd, "pred_p95": level + 1.645 * sd,
                "fold": d // horizon + 1,
            })
    products = pd.DataFrame({
        "sku_id": skus, "category": ["Cat1", "Cat1", "Cat2"],
        "unit_cost": [10.0, 12.0, 8.0], "selling_price": [20.0, 25.0, 15.0],
        "holding_cost_per_day": [0.10, 0.50, 0.20],
        "stockout_penalty_per_unit": [40.0, 2.0, 12.0],   # high / low / mid penalty-to-holding ratio
    })
    suppliers = pd.DataFrame({
        "supplier_id": ["S1", "S2", "S3"], "sku_id": skus,
        "base_lead_time_days": [5, 3, 7], "lead_time_std": [1.5, 0.5, 2.0],
        "expedited_shipping_cost": [150.0, 80.0, 120.0],
    })
    with sqlite3.connect(path) as conn:
        pd.DataFrame(rows).to_sql("forecast_predictions", conn, index=False)
        products.to_sql("products", conn, index=False)
        suppliers.to_sql("suppliers", conn, index=False)
    return path


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return make_db(tmp_path_factory.mktemp("db") / "supply_chain.db")


@pytest.fixture(scope="module")
def tables(db):
    return sim.load_inputs(db)


@pytest.fixture(scope="module")
def raw(tables):
    return sim.run_all(tables, sim.SimConfig(**FAST))


@pytest.fixture(scope="module")
def results(raw, tables):
    return sim.summarize(raw, tables["products"])


def _ctx(tables, sku="SKU_A", fold=1, cfg=None):
    cfg = cfg or sim.SimConfig(**FAST)
    fc = tables["forecast_predictions"]
    prod = tables["products"].set_index("sku_id").loc[sku]
    sup = tables["suppliers"].set_index("sku_id").loc[sku]
    return sim.build_context(sku, fold, fc[fc["sku_id"] == sku], prod, sup, cfg), cfg


# --------------------------------------------------------------------------- #
# Helper maths
# --------------------------------------------------------------------------- #
def test_fwd_sum_matches_manual_window_and_edge_pads():
    arr = np.arange(1.0, 11.0)           # 1..10
    out = sim.fwd_sum(arr, start=1, length=3)
    assert out[0] == arr[2:5].sum()      # t=0 -> arr[t+1+1 : t+1+1+3]
    assert out[-1] == 3 * arr[-1]        # fully past the end -> edge padded


def test_trailing_mean_includes_today_and_uses_history():
    history = np.full(7, 10.0)
    demand = np.array([[20.0, 20.0, 20.0]])
    tm = sim.trailing_mean(history, demand, 7)
    assert tm[0, 0] == pytest.approx((6 * 10 + 20) / 7)
    assert tm[0, 2] == pytest.approx((4 * 10 + 3 * 20) / 7)


def test_target_quantile_increases_with_penalty_ratio_and_is_clipped():
    cfg = sim.SimConfig()
    qs = [sim.target_quantile(p, 1.0, cfg) for p in (0.1, 1, 5, 20, 100, 10_000)]
    assert qs == sorted(qs)
    assert qs[0] == cfg.min_quantile and qs[-1] == cfg.max_quantile


def test_quantile_uplift_hits_forecast_quantiles_at_anchor_levels():
    p50, p80, p95 = np.array([10.0]), np.array([14.0]), np.array([20.0])
    assert sim.quantile_uplift(p50, p80, p95, 0.5)[0] == pytest.approx(0.0)
    assert sim.quantile_uplift(p50, p80, p95, 0.8)[0] == pytest.approx(4.0)
    assert sim.quantile_uplift(p50, p80, p95, 0.95)[0] == pytest.approx(10.0)
    assert sim.quantile_uplift(p50, p80, p95, 0.99)[0] > 10.0        # extrapolates upward
    qs = [sim.quantile_uplift(p50, p80, p95, q)[0] for q in (0.5, 0.65, 0.8, 0.9, 0.95, 0.99)]
    assert qs == sorted(qs)


# --------------------------------------------------------------------------- #
# Fairness / reproducibility
# --------------------------------------------------------------------------- #
def test_random_streams_reproducible_and_sku_specific(tables):
    ctx, cfg = _ctx(tables)
    a, b = sim.generate_streams(ctx, cfg, 0), sim.generate_streams(ctx, cfg, 0)
    c = sim.generate_streams(ctx, cfg, 1)
    for name in ("demand", "lead_time", "extra_days", "disrupted"):
        assert np.array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.demand, c.demand)


def test_policies_see_identical_demand(raw):
    for sku in {s for s, _ in raw}:
        base = raw[(sku, sim.NAIVE)]["demand_units"]
        for policy in (sim.P50, sim.RISK):
            assert np.array_equal(base, raw[(sku, policy)]["demand_units"])


def test_full_run_is_deterministic(db):
    cfg = sim.SimConfig(**FAST)
    pd.testing.assert_frame_equal(sim.run_simulation(db, cfg), sim.run_simulation(db, cfg))


def test_different_seed_changes_results(db):
    a = sim.run_simulation(db, sim.SimConfig(n_runs=60, seed=1))
    b = sim.run_simulation(db, sim.SimConfig(n_runs=60, seed=2))
    assert not np.allclose(a["total_cost"], b["total_cost"])


# --------------------------------------------------------------------------- #
# Result integrity
# --------------------------------------------------------------------------- #
def test_result_shape_and_levels(results):
    # 3 SKUs + 2 categories + 1 overall = 6 rows per policy
    assert len(results) == 6 * len(sim.POLICIES)
    assert set(results["level"]) == {"sku", "category", "overall"}
    assert set(results["policy"]) == set(sim.POLICIES)
    assert not results.isna().any().any()


def test_total_cost_is_sum_of_components(results):
    parts = results["holding_cost"] + results["stockout_cost"] + results["expedited_cost"]
    assert np.allclose(results["total_cost"], parts)


def test_metrics_within_valid_ranges(results):
    assert (results[["holding_cost", "stockout_cost", "expedited_cost"]] >= 0).all().all()
    assert results["fill_rate_pct"].between(0, 100).all()
    assert results["service_level_pct"].between(0, 100).all()
    assert (results["total_cost_p95"] >= results["total_cost"] * 0.999).all()


def test_aggregation_levels_are_consistent(results):
    for policy in sim.POLICIES:
        r = results[results["policy"] == policy]
        sku_total = r[r["level"] == "sku"]["total_cost"].sum()
        assert r[r["level"] == "category"]["total_cost"].sum() == pytest.approx(sku_total)
        assert r[r["level"] == "overall"]["total_cost"].iloc[0] == pytest.approx(sku_total)


def test_risk_policy_buys_more_service_on_high_penalty_sku(results):
    """SKU_A has a very high penalty/holding ratio -> risk policy must be at least as protective."""
    a = results[(results["sku_id"] == "SKU_A") & (results["level"] == "sku")].set_index("policy")
    assert a.loc[sim.RISK, "fill_rate_pct"] >= a.loc[sim.P50, "fill_rate_pct"]
    assert a.loc[sim.RISK, "stockout_cost"] <= a.loc[sim.P50, "stockout_cost"]


def test_risk_policy_holds_less_than_p50_on_low_penalty_sku(results):
    """SKU_B has a tiny penalty/holding ratio -> risk policy should not over-stock vs P50 + buffer."""
    b = results[(results["sku_id"] == "SKU_B") & (results["level"] == "sku")].set_index("policy")
    assert b.loc[sim.RISK, "holding_cost"] <= b.loc[sim.P50, "holding_cost"]


# --------------------------------------------------------------------------- #
# Core simulator edge cases
# --------------------------------------------------------------------------- #
def test_no_stockouts_with_huge_inventory_and_no_ordering(tables):
    ctx, cfg = _ctx(tables)
    streams = sim.generate_streams(ctx, cfg, 0)
    zeros = np.zeros(ctx.horizon)
    res = sim.simulate_fold(ctx, streams, zeros - 1, zeros, initial_inventory=1e9)
    assert res["unmet_units"].sum() == 0 and res["stockout_cost"].sum() == 0
    assert res["expedited_cost"].sum() == 0
    assert (res["holding_cost"] > 0).all()


def test_zero_inventory_and_no_ordering_gives_zero_fill_rate(tables):
    ctx, cfg = _ctx(tables)
    streams = sim.generate_streams(ctx, cfg, 0)
    zeros = np.zeros(ctx.horizon)
    res = sim.simulate_fold(ctx, streams, zeros - 1, zeros, initial_inventory=0.0)
    assert np.allclose(res["unmet_units"], res["demand_units"])
    assert res["holding_cost"].sum() == 0


def test_expedite_only_triggered_with_disruptions(tables):
    cfg = sim.SimConfig(n_runs=60, seed=7, disruption_prob=0.0)
    ctx, _ = _ctx(tables, cfg=cfg)
    streams = sim.generate_streams(ctx, cfg, 0)
    rop, target = sim.policy_naive(ctx, cfg, sim.trailing_mean(ctx.history, streams.demand, 7))
    res = sim.simulate_fold(ctx, streams, rop, target, initial_inventory=0.0)
    assert res["expedited_cost"].sum() == 0


def test_more_disruptions_never_reduce_expected_cost(tables):
    base = sim.SimConfig(n_runs=200, seed=3, disruption_prob=0.0)
    hot = sim.SimConfig(n_runs=200, seed=3, disruption_prob=0.30)
    ra = sim.run_all(tables, base)
    rb = sim.run_all(tables, hot)
    cost = lambda r: sum(v["stockout_cost"].mean() + v["expedited_cost"].mean() for v in r.values())  # noqa: E731
    assert cost(rb) >= cost(ra)


# --------------------------------------------------------------------------- #
# I/O and CLI
# --------------------------------------------------------------------------- #
def test_load_inputs_validates_schema(tmp_path):
    path = tmp_path / "bad.db"
    with sqlite3.connect(path) as conn:
        pd.DataFrame({"sku_id": ["x"]}).to_sql("forecast_predictions", conn, index=False)
        pd.DataFrame({"sku_id": ["x"]}).to_sql("products", conn, index=False)
        pd.DataFrame({"sku_id": ["x"]}).to_sql("suppliers", conn, index=False)
    with pytest.raises(ValueError):
        sim.load_inputs(path)
    with pytest.raises(FileNotFoundError):
        sim.load_inputs(tmp_path / "missing.db")


def test_save_results_roundtrip(tmp_path, results):
    db, csv = tmp_path / "x.db", tmp_path / "out" / "r.csv"
    sim.save_results(results, db, csv)
    assert len(pd.read_csv(csv)) == len(results)
    with sqlite3.connect(db) as conn:
        back = pd.read_sql_query("SELECT * FROM simulation_results", conn)
    assert list(back.columns) == list(results.columns) and len(back) == len(results)


def test_main_end_to_end(tmp_path, capsys):
    db = make_db(tmp_path / "e2e.db")
    csv = tmp_path / "simulation_results.csv"
    out = sim.main(["--db", str(db), "--out-csv", str(csv), "--runs", "30", "--seed", "5"])
    text = capsys.readouterr().out
    assert csv.exists() and len(out) == 18
    assert "EXECUTIVE SUMMARY" in text and "Risk-adjusted quantile" in text and "BY CATEGORY" in text