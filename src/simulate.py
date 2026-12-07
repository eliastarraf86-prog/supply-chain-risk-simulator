"""Monte Carlo inventory simulation: compare three replenishment policies.

Run with:  python src/simulate.py  [--runs 500] [--seed 42]

Inputs  (data/supply_chain.db): forecast_predictions, products, suppliers
Outputs (data/simulation_results.csv + `simulation_results` table in the DB)

Simulation design
-----------------
* Every SKU x fold (30-day out-of-fold test window) is simulated `n_runs` times.
  Costs / units are summed over the folds, so one "run" = the full 90-day test period.
* Demand realisation = out-of-fold `actual_demand` x log-normal execution noise
  (`demand_noise_cv`; set to 0 to replay actuals exactly).
* Supplier lead time = round(Normal(base, std)), min 1 day, plus an occasional
  disruption spike (probability `disruption_prob`, +3..10 days).
* Lost-sales model: unmet demand is lost and charged `stockout_penalty_per_unit`.
* Holding cost = end-of-day on-hand units x `holding_cost_per_day`.
* Expedited shipping (same rule for every policy): when an order is placed, the
  supplier signals a disruption AND on-hand stock is below the median forecast
  lead-time demand, the order is expedited. It arrives after the base lead time
  and costs `expedited_shipping_cost` (treated as a flat fee per expedited order).
* Fairness: all random draws for a (SKU, fold) are generated ONCE from a seed
  derived from (seed, sku index, fold) and reused by all policies (common random
  numbers). Every policy also starts from the same initial inventory.
* Review period is daily; an order is placed at end of day when inventory
  position (on hand + on order) <= reorder point, up to an order-up-to level.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "supply_chain.db"
CSV_PATH = PROJECT_ROOT / "data" / "simulation_results.csv"

NAIVE, P50, RISK = "naive_7d", "p50_forecast", "risk_adjusted_quantile"
POLICIES = (NAIVE, P50, RISK)
POLICY_LABELS = {
    NAIVE: "Naive 7-day rule",
    P50: "P50 forecast + buffer",
    RISK: "Risk-adjusted quantile",
}

_ND = NormalDist()
Z80 = _ND.inv_cdf(0.80)
Z95 = _ND.inv_cdf(0.95)


# --------------------------------------------------------------------------- #
# Configuration & data containers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SimConfig:
    n_runs: int = 500
    seed: int = 42
    cycle_days: int = 7               # order-up-to = reorder point + this many days of demand
    static_buffer_days: float = 2.0   # P50 policy: static buffer in days of demand
    holding_horizon_days: float = 7.0  # converts penalty/holding ratio into a target quantile
    demand_noise_cv: float = 0.10     # execution noise on actual demand (0 = replay actuals)
    disruption_prob: float = 0.05     # per-order probability of a lead-time spike
    disruption_extra_days: tuple = (3, 10)  # inclusive range of extra days on a spike
    min_quantile: float = 0.50
    max_quantile: float = 0.99
    history_days: int = 7             # trailing window of the naive policy


@dataclass
class SkuFoldContext:
    sku_id: object
    fold: int
    actual: np.ndarray
    p50: np.ndarray
    p80: np.ndarray
    p95: np.ndarray
    history: np.ndarray               # demand observed before the window (naive policy warm-up)
    lead_days: int                    # base lead time, integer days >= 1
    lead_std: float
    expedite_fee: float
    holding: float
    penalty: float
    cycle_days: int

    @property
    def horizon(self) -> int:
        return len(self.actual)


@dataclass
class RandomStreams:
    demand: np.ndarray        # (runs, T) realised demand, integer units
    lead_time: np.ndarray     # (runs, T) lead time of an order placed on day t (no spike)
    extra_days: np.ndarray    # (runs, T) disruption spike days (0 if none)
    disrupted: np.ndarray     # (runs, T) bool


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
_REQUIRED = {
    "forecast_predictions": ["sku_id", "date", "actual_demand", "pred_p50", "pred_p80", "pred_p95", "fold"],
    "products": ["sku_id", "category", "unit_cost", "selling_price", "holding_cost_per_day",
                 "stockout_penalty_per_unit"],
    "suppliers": ["supplier_id", "sku_id", "base_lead_time_days", "lead_time_std", "expedited_shipping_cost"],
}


def load_inputs(db_path: Path | str) -> dict[str, pd.DataFrame]:
    """Load and validate the three input tables."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    with sqlite3.connect(db_path) as conn:
        tables = {name: pd.read_sql_query(f"SELECT * FROM {name}", conn) for name in _REQUIRED}
    for name, cols in _REQUIRED.items():
        missing = set(cols) - set(tables[name].columns)
        if missing:
            raise ValueError(f"Table '{name}' is missing columns: {sorted(missing)}")

    fc = tables["forecast_predictions"].copy()
    fc["date"] = pd.to_datetime(fc["date"])
    fc = fc.dropna(subset=_REQUIRED["forecast_predictions"])
    # Enforce monotone quantiles and non-negativity so downstream maths is safe.
    fc["pred_p50"] = fc["pred_p50"].clip(lower=0)
    fc["pred_p80"] = np.maximum(fc["pred_p80"], fc["pred_p50"])
    fc["pred_p95"] = np.maximum(fc["pred_p95"], fc["pred_p80"])
    fc["actual_demand"] = fc["actual_demand"].clip(lower=0)
    fc["fold"] = fc["fold"].astype(int)
    tables["forecast_predictions"] = fc.sort_values(["sku_id", "date"]).reset_index(drop=True)

    # One supplier profile per SKU (average if several suppliers serve a SKU).
    sup = (tables["suppliers"].groupby("sku_id", as_index=False)
           .agg(base_lead_time_days=("base_lead_time_days", "mean"),
                lead_time_std=("lead_time_std", "mean"),
                expedited_shipping_cost=("expedited_shipping_cost", "mean")))
    tables["suppliers"] = sup

    skus = set(fc["sku_id"].unique())
    for name in ("products", "suppliers"):
        absent = skus - set(tables[name]["sku_id"])
        if absent:
            raise ValueError(f"SKUs in forecast_predictions missing from '{name}': {sorted(absent)[:5]}")
    return tables


# --------------------------------------------------------------------------- #
# Forecast-window helpers
# --------------------------------------------------------------------------- #
def fwd_sum(arr: np.ndarray, start: int, length: int) -> np.ndarray:
    """Element t = sum(arr[t+1+start : t+1+start+length]); edge-padded past the window end."""
    pad = np.concatenate([arr, np.full(1 + start + length, arr[-1])])
    cs = np.concatenate([[0.0], np.cumsum(pad)])
    t = np.arange(len(arr))
    a = t + 1 + start
    return cs[a + length] - cs[a]


def trailing_mean(history: np.ndarray, demand: np.ndarray, window: int) -> np.ndarray:
    """(runs, T): mean of the `window` demands ending on day t (inclusive), using pre-window history."""
    runs, horizon = demand.shape
    ext = np.concatenate([np.broadcast_to(history[-window:], (runs, window)), demand], axis=1)
    cs = np.concatenate([np.zeros((runs, 1)), np.cumsum(ext, axis=1)], axis=1)
    t = np.arange(horizon)
    return (cs[:, t + window + 1] - cs[:, t + 1]) / window


# --------------------------------------------------------------------------- #
# Policies: each returns (reorder_point, order_up_to) broadcastable to (runs, T)
# --------------------------------------------------------------------------- #
def target_quantile(penalty: float, holding: float, cfg: SimConfig) -> float:
    """Service-level target from the asymmetric cost ratio (newsvendor critical ratio).

    ratio = stockout_penalty_per_unit / holding_cost_per_day;  q = ratio / (ratio + H)
    where H = `holding_horizon_days`. Clipped to [min_quantile, max_quantile].
    """
    ratio = penalty / max(holding, 1e-9)
    q = ratio / (ratio + cfg.holding_horizon_days)
    return float(np.clip(q, cfg.min_quantile, cfg.max_quantile))


def quantile_uplift(p50: np.ndarray, p80: np.ndarray, p95: np.ndarray, q: float) -> np.ndarray:
    """Per-day (Q_q - P50): scales between the forecast quantiles in normal-z space.

    q in [0.5, 0.8]: linear from P50 to P80; (0.8, 0.95]: linear P80 -> P95;
    above 0.95: extrapolated along the P80->P95 slope.
    """
    zq = _ND.inv_cdf(q)
    d80 = np.maximum(p80 - p50, 0.0)
    d95 = np.maximum(p95 - p50, d80)
    if zq <= Z80:
        return d80 * zq / Z80
    return d80 + (d95 - d80) / (Z95 - Z80) * (zq - Z80)


def policy_naive(ctx: SkuFoldContext, cfg: SimConfig, tmean: np.ndarray):
    """Static rule of thumb: ROP = 7-day average demand x lead time; order up to ROP + cycle cover."""
    rop = tmean * ctx.lead_days
    return rop, rop + tmean * ctx.cycle_days


def policy_p50(ctx: SkuFoldContext, cfg: SimConfig, tmean: np.ndarray):
    """Median forecast over the lead time + a static buffer (days of demand)."""
    ltd = fwd_sum(ctx.p50, 0, ctx.lead_days)
    cycle = fwd_sum(ctx.p50, ctx.lead_days, ctx.cycle_days)
    rop = ltd + cfg.static_buffer_days * ltd / ctx.lead_days
    return rop, rop + cycle


def policy_risk(ctx: SkuFoldContext, cfg: SimConfig, tmean: np.ndarray):
    """Quantile-scaled safety stock driven by the penalty/holding ratio and lead-time variability.

    safety = sqrt( demand_uncertainty^2 + lead_time_uncertainty^2 ) where
      demand_uncertainty   = sqrt(sum_t (Q_q,t - P50_t)^2) over the lead time
      lead_time_uncertainty = z_q * mean_daily_P50 * lead_time_std
    """
    q = target_quantile(ctx.penalty, ctx.holding, cfg)
    zq = _ND.inv_cdf(q)
    uplift = quantile_uplift(ctx.p50, ctx.p80, ctx.p95, q)
    ltd = fwd_sum(ctx.p50, 0, ctx.lead_days)
    cycle = fwd_sum(ctx.p50, ctx.lead_days, ctx.cycle_days)
    ss_demand_sq = fwd_sum(uplift ** 2, 0, ctx.lead_days)
    ss_lead_sq = (zq * ltd / ctx.lead_days * ctx.lead_std) ** 2
    rop = ltd + np.sqrt(ss_demand_sq + ss_lead_sq)
    return rop, rop + cycle


POLICY_FUNCS: dict[str, Callable] = {NAIVE: policy_naive, P50: policy_p50, RISK: policy_risk}


# --------------------------------------------------------------------------- #
# Random streams & core simulation
# --------------------------------------------------------------------------- #
def generate_streams(ctx: SkuFoldContext, cfg: SimConfig, sku_idx: int) -> RandomStreams:
    """All randomness for one (SKU, fold) - drawn once, shared by every policy."""
    rng = np.random.default_rng([cfg.seed, sku_idx, ctx.fold])
    shape = (cfg.n_runs, ctx.horizon)

    sigma = np.sqrt(np.log1p(cfg.demand_noise_cv ** 2))
    mult = np.exp(rng.normal(-0.5 * sigma ** 2, sigma, size=shape)) if sigma > 0 else np.ones(shape)
    demand = np.rint(ctx.actual[None, :] * mult)

    lead = np.clip(np.rint(ctx.lead_days + ctx.lead_std * rng.standard_normal(shape)), 1, None).astype(int)
    disrupted = rng.random(shape) < cfg.disruption_prob
    lo, hi = cfg.disruption_extra_days
    extra = rng.integers(lo, hi + 1, size=shape) * disrupted
    return RandomStreams(demand=demand, lead_time=lead, extra_days=extra, disrupted=disrupted)


def simulate_fold(ctx: SkuFoldContext, streams: RandomStreams, rop: np.ndarray, target: np.ndarray,
                  initial_inventory: float) -> dict[str, np.ndarray]:
    """Vectorised (across runs) daily inventory simulation. Returns per-run totals."""
    runs, horizon = streams.demand.shape
    rop = np.broadcast_to(rop, (runs, horizon))
    target = np.broadcast_to(target, (runs, horizon))
    ltd_ref = fwd_sum(ctx.p50, 0, ctx.lead_days)   # policy-independent expedite trigger

    total_lead = streams.lead_time + streams.extra_days
    arrivals = np.zeros((runs, horizon + int(total_lead.max()) + 2))
    idx = np.arange(runs)
    on_hand = np.full(runs, float(initial_inventory))
    on_order = np.zeros(runs)
    hold_units = np.zeros(runs)
    unmet = np.zeros(runs)
    stockout_days = np.zeros(runs)
    expedites = np.zeros(runs)

    for t in range(horizon):
        received = arrivals[:, t]
        on_hand += received
        on_order -= received

        demand = streams.demand[:, t]
        sold = np.minimum(on_hand, demand)
        short = demand - sold
        on_hand -= sold
        hold_units += on_hand
        unmet += short
        stockout_days += short > 0

        position = on_hand + on_order
        qty = np.where(position <= rop[:, t], np.maximum(target[:, t] - position, 0.0), 0.0)
        placing = qty > 0
        expedite = placing & streams.disrupted[:, t] & (on_hand < ltd_ref[t])
        lead = np.where(expedite, ctx.lead_days, total_lead[:, t])
        np.add.at(arrivals, (idx, t + lead), qty)
        on_order += qty
        expedites += expedite

    return {
        "holding_cost": hold_units * ctx.holding,
        "stockout_cost": unmet * ctx.penalty,
        "expedited_cost": expedites * ctx.expedite_fee,
        "unmet_units": unmet,
        "demand_units": streams.demand.sum(axis=1),
        "stockout_days": stockout_days,
        "days": np.full(runs, float(horizon)),
    }


def build_context(sku_id, fold: int, fc_sku: pd.DataFrame, product: pd.Series, supplier: pd.Series,
                  cfg: SimConfig) -> SkuFoldContext:
    window = fc_sku[fc_sku["fold"] == fold].sort_values("date")
    past = fc_sku[fc_sku["date"] < window["date"].min()]["actual_demand"].to_numpy(float)
    history = past[-cfg.history_days:]
    if len(history) < cfg.history_days:   # warm-up for the first fold: fall back to the forecast
        fill = np.full(cfg.history_days - len(history), window["pred_p50"].iloc[0])
        history = np.concatenate([fill, history])
    return SkuFoldContext(
        sku_id=sku_id, fold=int(fold),
        actual=window["actual_demand"].to_numpy(float),
        p50=window["pred_p50"].to_numpy(float),
        p80=window["pred_p80"].to_numpy(float),
        p95=window["pred_p95"].to_numpy(float),
        history=history,
        lead_days=max(1, int(round(supplier["base_lead_time_days"]))),
        lead_std=float(supplier["lead_time_std"]),
        expedite_fee=float(supplier["expedited_shipping_cost"]),
        holding=float(product["holding_cost_per_day"]),
        penalty=float(product["stockout_penalty_per_unit"]),
        cycle_days=cfg.cycle_days,
    )


def run_all(tables: dict[str, pd.DataFrame], cfg: SimConfig) -> dict[tuple, dict[str, np.ndarray]]:
    """Simulate every SKU x fold x policy. Returns {(sku, policy): per-run totals over all folds}."""
    fc = tables["forecast_predictions"]
    products = tables["products"].set_index("sku_id")
    suppliers = tables["suppliers"].set_index("sku_id")
    out: dict[tuple, dict[str, np.ndarray]] = {}

    for sku_idx, sku in enumerate(sorted(fc["sku_id"].unique())):
        fc_sku = fc[fc["sku_id"] == sku]
        for fold in sorted(fc_sku["fold"].unique()):
            ctx = build_context(sku, fold, fc_sku, products.loc[sku], suppliers.loc[sku], cfg)
            streams = generate_streams(ctx, cfg, sku_idx)
            init = (ctx.lead_days + ctx.cycle_days) * ctx.p50.mean()   # identical for all policies
            tmean = trailing_mean(ctx.history, streams.demand, cfg.history_days)
            for policy in POLICIES:
                rop, target = POLICY_FUNCS[policy](ctx, cfg, tmean)
                res = simulate_fold(ctx, streams, rop, target, init)
                if (sku, policy) not in out:
                    out[(sku, policy)] = res
                else:
                    for k, v in res.items():
                        out[(sku, policy)][k] = out[(sku, policy)][k] + v
    return out


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _metrics(parts: list[dict[str, np.ndarray]]) -> dict[str, float]:
    """Aggregate per-run arrays (summed across the given SKUs) into summary metrics."""
    tot = {k: sum(p[k] for p in parts) for k in parts[0]}
    total_cost = tot["holding_cost"] + tot["stockout_cost"] + tot["expedited_cost"]
    demand = tot["demand_units"].mean()
    return {
        "n_runs": len(total_cost),
        "holding_cost": tot["holding_cost"].mean(),
        "stockout_cost": tot["stockout_cost"].mean(),
        "expedited_cost": tot["expedited_cost"].mean(),
        "total_cost": total_cost.mean(),
        "total_cost_std": total_cost.std(ddof=1) if len(total_cost) > 1 else 0.0,
        "total_cost_p95": float(np.percentile(total_cost, 95)),
        "fill_rate_pct": 100.0 * (1.0 - tot["unmet_units"].mean() / demand) if demand > 0 else 100.0,
        "service_level_pct": 100.0 * (1.0 - tot["stockout_days"].mean() / tot["days"].mean()),
    }


def summarize(raw: dict[tuple, dict[str, np.ndarray]], products: pd.DataFrame) -> pd.DataFrame:
    """Long-format results with level in {'sku', 'category', 'overall'}."""
    category = products.set_index("sku_id")["category"].to_dict()
    skus = sorted({s for s, _ in raw})
    rows = []
    for policy in POLICIES:
        for sku in skus:
            rows.append({"level": "sku", "category": category[sku], "sku_id": sku, "policy": policy,
                         "n_skus": 1, **_metrics([raw[(sku, policy)]])})
        for cat in sorted({category[s] for s in skus}):
            members = [s for s in skus if category[s] == cat]
            rows.append({"level": "category", "category": cat, "sku_id": "ALL", "policy": policy,
                         "n_skus": len(members), **_metrics([raw[(s, policy)] for s in members])})
        rows.append({"level": "overall", "category": "ALL", "sku_id": "ALL", "policy": policy,
                     "n_skus": len(skus), **_metrics([raw[(s, policy)] for s in skus])})
    cols = ["level", "category", "sku_id", "policy", "n_skus", "n_runs", "holding_cost", "stockout_cost",
            "expedited_cost", "total_cost", "total_cost_std", "total_cost_p95", "fill_rate_pct",
            "service_level_pct"]
    return pd.DataFrame(rows)[cols]


def run_simulation(db_path: Path | str = DB_PATH, cfg: SimConfig | None = None) -> pd.DataFrame:
    cfg = cfg or SimConfig()
    tables = load_inputs(db_path)
    raw = run_all(tables, cfg)
    return summarize(raw, tables["products"])


def save_results(results: pd.DataFrame, db_path: Path | str, csv_path: Path | str) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(csv_path, index=False)
    with sqlite3.connect(db_path) as conn:
        results.to_sql("simulation_results", conn, if_exists="replace", index=False)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_executive_summary(results: pd.DataFrame, cfg: SimConfig) -> None:
    pd.options.display.float_format = "{:,.1f}".format
    width = 100
    overall = results[results["level"] == "overall"].set_index("policy").loc[list(POLICIES)]
    base = overall.loc[NAIVE, "total_cost"]

    print("=" * width)
    print("EXECUTIVE SUMMARY - INVENTORY POLICY COMPARISON".center(width))
    n_skus, n_runs = int(overall["n_skus"].iloc[0]), int(overall["n_runs"].iloc[0])
    print(f"{n_skus} SKUs | {n_runs} Monte Carlo runs per SKU/policy | 3 x 30-day out-of-fold windows | "
          f"seed {cfg.seed}".center(width))
    print("=" * width)

    table = pd.DataFrame({
        "Holding $": overall["holding_cost"],
        "Stockout $": overall["stockout_cost"],
        "Expedite $": overall["expedited_cost"],
        "Total $": overall["total_cost"],
        "vs Naive %": 100.0 * (overall["total_cost"] / base - 1.0),
        "P95 Total $": overall["total_cost_p95"],
        "Fill Rate %": overall["fill_rate_pct"],
        "In-Stock Days %": overall["service_level_pct"],
    })
    table.index = [POLICY_LABELS[p] for p in table.index]
    print("\nOVERALL (mean cost per 90-day test period, all SKUs)\n")
    print(table.to_string())

    best = overall["total_cost"].idxmin()
    saving = base - overall.loc[best, "total_cost"]
    print(f"\n-> Lowest expected total cost: {POLICY_LABELS[best]} "
          f"({saving:,.0f} below the naive rule, {100 * saving / base:.1f}%).")
    best_p95 = overall["total_cost_p95"].idxmin()
    print(f"-> Lowest tail risk (P95 total cost): {POLICY_LABELS[best_p95]}.")

    cat = results[results["level"] == "category"]
    pivot = cat.pivot_table(index="category", columns="policy", values="total_cost")[list(POLICIES)]
    fill = cat.pivot_table(index="category", columns="policy", values="fill_rate_pct")[list(POLICIES)]
    out = pd.concat({"Total $": pivot, "Fill Rate %": fill}, axis=1)
    short = {NAIVE: "Naive", P50: "P50", RISK: "Risk-adj"}
    out.columns = [f"{a} | {short[b]}" for a, b in out.columns]
    print("\nBY CATEGORY\n")
    print(out.to_string())

    sku = results[results["level"] == "sku"]
    winners = sku.loc[sku.groupby("sku_id")["total_cost"].idxmin(), "policy"].value_counts()
    print("\nSKUs where each policy has the lowest expected total cost:")
    for p in POLICIES:
        print(f"   {POLICY_LABELS[p]:<26} {int(winners.get(p, 0)):>3}")
    print("=" * width)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Monte Carlo inventory policy simulation")
    parser.add_argument("--db", default=str(DB_PATH), help="SQLite database path")
    parser.add_argument("--out-csv", default=str(CSV_PATH), help="Output CSV path")
    parser.add_argument("--runs", type=int, default=500, help="Monte Carlo runs per SKU/policy")
    parser.add_argument("--seed", type=int, default=42, help="Master random seed")
    args = parser.parse_args(argv)

    cfg = SimConfig(n_runs=args.runs, seed=args.seed)
    results = run_simulation(args.db, cfg)
    save_results(results, args.db, args.out_csv)
    print_executive_summary(results, cfg)
    print(f"\nSaved {len(results)} rows -> {args.out_csv} and table 'simulation_results' in {args.db}")
    return results


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"Error: {exc}")