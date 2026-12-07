"""Generate a synthetic supply-chain SQLite database.

Run from the repo root:

    python src/generate_data.py

Output: data/supply_chain.db with three tables

    products     (sku_id, category, unit_cost, selling_price,
                  holding_cost_per_day, stockout_penalty_per_unit)
    suppliers    (supplier_id, sku_id, base_lead_time_days, lead_time_std,
                  expedited_shipping_cost)
    daily_sales  (date, sku_id, units_sold, promo_flag, stock_on_hand)

How the data is built
---------------------
1. Demand per SKU = base level x trend x weekly pattern x annual seasonality
   x holiday spikes x promo lift, drawn from an over-dispersed Poisson
   (gamma-Poisson) so it is noisy like real retail demand.
2. Each SKU is then run through a simple (s, S) reorder-point inventory policy
   fed by its primary supplier. Supplier lead times are random and
   occasionally disrupted (multi-week slowdowns shared by all SKUs from that
   supplier). When stock runs out, units_sold is capped by what was on the
   shelf, so stockouts show up in the data (censored demand), just like in
   real sales logs.
3. About 2% of daily_sales rows are corrupted (negatives, nulls, exact
   duplicates) to give the later cleaning step something real to do.

Everything is seeded, so the same seed always reproduces the same database.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
SEED = 42
N_SKUS = 25
N_DAYS = 730                  # two years
START_DATE = "2023-01-01"
N_SUPPLIERS = 8
SECONDARY_SUPPLIER_SHARE = 0.30   # share of SKUs that also have a backup supplier
ISSUE_RATE = 0.02                 # fraction of daily_sales rows to corrupt

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "supply_chain.db"

# Per-category assumptions. Ranges are (low, high) and sampled uniformly per SKU.
CATEGORIES: dict[str, dict] = {
    "Electronics": dict(
        cost=(40, 400), margin=(1.25, 1.55), demand=(4, 25), hold_rate=(0.25, 0.35),
        penalty_mult=(1.5, 2.5), lead_time=(20, 45), holiday_sens=1.2,
        annual_amp=0.05, annual_phase=0,
        weekly=[0.90, 0.90, 0.90, 1.00, 1.10, 1.20, 1.00],
    ),
    "Grocery": dict(
        cost=(1, 8), margin=(1.20, 1.50), demand=(60, 300), hold_rate=(0.30, 0.45),
        penalty_mult=(1.0, 1.8), lead_time=(3, 10), holiday_sens=0.5,
        annual_amp=0.03, annual_phase=0,
        weekly=[0.95, 0.90, 0.90, 0.95, 1.10, 1.20, 1.00],
    ),
    "Apparel": dict(
        cost=(8, 60), margin=(1.8, 2.6), demand=(10, 60), hold_rate=(0.20, 0.30),
        penalty_mult=(1.2, 2.0), lead_time=(25, 50), holiday_sens=0.9,
        annual_amp=0.20, annual_phase=100,     # summer-leaning peak
        weekly=[0.85, 0.85, 0.90, 0.95, 1.10, 1.30, 1.05],
    ),
    "Home & Kitchen": dict(
        cost=(10, 120), margin=(1.4, 1.9), demand=(8, 45), hold_rate=(0.18, 0.28),
        penalty_mult=(1.3, 2.2), lead_time=(14, 35), holiday_sens=0.8,
        annual_amp=0.06, annual_phase=330,
        weekly=[0.90, 0.85, 0.90, 0.95, 1.10, 1.25, 1.05],
    ),
    "Health & Beauty": dict(
        cost=(3, 30), margin=(1.6, 2.4), demand=(20, 120), hold_rate=(0.20, 0.30),
        penalty_mult=(1.4, 2.4), lead_time=(7, 21), holiday_sens=0.7,
        annual_amp=0.08, annual_phase=15,
        weekly=[0.95, 0.90, 0.95, 1.00, 1.05, 1.15, 1.00],
    ),
}


# --------------------------------------------------------------------------- #
# Calendar effects
# --------------------------------------------------------------------------- #
def holiday_uplift(dates: pd.DatetimeIndex) -> np.ndarray:
    """Return a 'raw' holiday intensity per date (0 = normal day).

    Each SKU scales this by its category's holiday sensitivity:
        multiplier = 1 + sensitivity * uplift
    Negative values model the Christmas Day shutdown.
    """
    uplift = np.zeros(len(dates))
    for i, d in enumerate(dates):
        y = d.year
        # Black Friday weekend: Friday after the 4th Thursday of November.
        nov1 = pd.Timestamp(y, 11, 1)
        first_thu = nov1 + pd.Timedelta(days=(3 - nov1.weekday()) % 7)
        black_friday = first_thu + pd.Timedelta(days=22)
        delta = (d - black_friday).days
        if 0 <= delta <= 3:                 # Black Friday -> Cyber Monday
            uplift[i] = max(uplift[i], 1.0)
        elif -7 <= delta < 0:               # build-up week
            uplift[i] = max(uplift[i], 0.35)

        # Christmas: ramp up from Dec 10, closed on the 25th, mild post-holiday bump.
        if d.month == 12 and 10 <= d.day <= 24:
            uplift[i] = max(uplift[i], 0.8 * (d.day - 9) / 15)
        elif d.month == 12 and d.day == 25:
            uplift[i] = -0.6
        elif d.month == 12 and d.day >= 26:
            uplift[i] = max(uplift[i], 0.3)

        # Valentine's Day ramp.
        if d.month == 2 and 9 <= d.day <= 14:
            uplift[i] = max(uplift[i], 0.5 * (d.day - 8) / 6)

        # Back-to-school.
        if d.month == 8 and d.day <= 25:
            uplift[i] = max(uplift[i], 0.25)
    return uplift


# --------------------------------------------------------------------------- #
# Table builders
# --------------------------------------------------------------------------- #
def build_products(rng: np.random.Generator) -> pd.DataFrame:
    """25 SKUs spread across categories with realistic cost/price relationships."""
    cat_names = list(CATEGORIES)
    # Round-robin so every category is represented, then shuffle the order.
    cats = [cat_names[i % len(cat_names)] for i in range(N_SKUS)]
    rng.shuffle(cats)

    rows = []
    for i, cat in enumerate(cats, start=1):
        c = CATEGORIES[cat]
        unit_cost = round(rng.uniform(*c["cost"]), 2)
        selling_price = round(unit_cost * rng.uniform(*c["margin"]), 2)
        annual_hold = rng.uniform(*c["hold_rate"])          # % of cost per year
        margin = selling_price - unit_cost
        rows.append(dict(
            sku_id=f"SKU{i:03d}",
            category=cat,
            unit_cost=unit_cost,
            selling_price=selling_price,
            holding_cost_per_day=round(unit_cost * annual_hold / 365, 4),
            # Lost margin plus goodwill damage, as a multiple of unit margin.
            stockout_penalty_per_unit=round(margin * rng.uniform(*c["penalty_mult"]), 2),
        ))
    return pd.DataFrame(rows)


def build_suppliers(products: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Each SKU gets a primary supplier; ~30% also get a more expensive backup.

    Several SKUs share a supplier, so one disruption hits many SKUs at once.
    The first row per SKU is the primary supplier (used by the inventory sim).
    """
    supplier_ids = [f"SUP{i:02d}" for i in range(1, N_SUPPLIERS + 1)]
    rows = []
    for _, p in products.iterrows():
        c = CATEGORIES[p["category"]]
        primary = rng.choice(supplier_ids)
        chosen = [(primary, False)]
        if rng.random() < SECONDARY_SUPPLIER_SHARE:
            backup = rng.choice([s for s in supplier_ids if s != primary])
            chosen.append((backup, True))

        sku_lead = rng.uniform(*c["lead_time"])
        for supplier_id, is_backup in chosen:
            base_lt = sku_lead * (rng.uniform(1.15, 1.4) if is_backup else 1.0)
            base_lt = int(round(max(2, base_lt)))
            rows.append(dict(
                supplier_id=supplier_id,
                sku_id=p["sku_id"],
                base_lead_time_days=base_lt,
                lead_time_std=round(base_lt * rng.uniform(0.08, 0.25), 2),
                # Per-unit surcharge for air freight / priority handling.
                expedited_shipping_cost=round(p["unit_cost"] * rng.uniform(0.10, 0.35), 2),
            ))
    return pd.DataFrame(rows)


def build_disruption_calendar(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Per-supplier daily lead-time multiplier (1.0 = normal operations).

    Each supplier suffers ~3 disruptions over two years, lasting 2-6 weeks and
    stretching lead times by 1.5x-3x (port congestion, factory shutdown, ...).
    """
    calendar = {}
    for supplier_id in (f"SUP{i:02d}" for i in range(1, N_SUPPLIERS + 1)):
        mult = np.ones(N_DAYS)
        for _ in range(rng.poisson(3)):
            start = int(rng.integers(0, N_DAYS - 14))
            length = int(rng.integers(14, 43))
            mult[start:start + length] = np.maximum(
                mult[start:start + length], rng.uniform(1.5, 3.0)
            )
        calendar[supplier_id] = mult
    return calendar


def simulate_promo_flags(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random 3-7 day promo windows (~8% of days) and the lift of each window."""
    flags = np.zeros(N_DAYS, dtype=int)
    lift = np.ones(N_DAYS)
    day = 0
    while day < N_DAYS:
        if rng.random() < 0.018:
            length = int(rng.integers(3, 8))
            window = slice(day, min(day + length, N_DAYS))
            flags[window] = 1
            lift[window] = rng.uniform(1.25, 1.9)
            # Post-promo "pull-forward" dip: customers already stocked up.
            dip_end = min(day + length + 3, N_DAYS)
            lift[min(day + length, N_DAYS):dip_end] = 0.9
            day += length + 3
        else:
            day += 1
    return flags, lift


def build_daily_sales(products: pd.DataFrame, suppliers: pd.DataFrame,
                      rng: np.random.Generator) -> pd.DataFrame:
    """Simulate demand and inventory for every SKU and return the daily panel."""
    dates = pd.date_range(START_DATE, periods=N_DAYS, freq="D")
    day_of_week = dates.dayofweek.to_numpy()
    day_of_year = dates.dayofyear.to_numpy()
    raw_holiday = holiday_uplift(dates)
    disruptions = build_disruption_calendar(rng)

    frames = []
    for _, p in products.iterrows():
        c = CATEGORIES[p["category"]]
        sup = suppliers[suppliers["sku_id"] == p["sku_id"]].iloc[0]   # primary supplier

        # ---- 1. Demand --------------------------------------------------- #
        base = rng.uniform(*c["demand"])
        trend = 1 + rng.uniform(-0.10, 0.25) * np.arange(N_DAYS) / 365
        weekly = np.array(c["weekly"])[day_of_week]
        annual = 1 + c["annual_amp"] * np.sin(2 * np.pi * (day_of_year - c["annual_phase"]) / 365)
        holiday = 1 + c["holiday_sens"] * raw_holiday
        promo_flag, promo_lift = simulate_promo_flags(rng)

        mean_demand = base * trend * weekly * annual * holiday * promo_lift
        # Gamma-Poisson: variance > mean, as in real demand data.
        demand = rng.poisson(rng.gamma(shape=8, scale=mean_demand / 8))

        # ---- 2. Inventory policy (s, S) with a lossy supply chain -------- #
        lt_mean, lt_std = sup["base_lead_time_days"], sup["lead_time_std"]
        sigma_d = 0.5 * base                                  # rough daily demand std
        z = rng.uniform(1.0, 2.0)                             # service-level aggressiveness
        # Safety stock covers both demand noise and lead-time variability.
        safety_stock = z * np.sqrt(lt_mean * sigma_d**2 + (base * lt_std) ** 2)
        reorder_point = base * lt_mean + safety_stock
        order_up_to = reorder_point + base * rng.integers(14, 31)   # 2-4 week cycle

        on_hand = int(order_up_to)
        pipeline: list[tuple[int, int]] = []                  # (arrival_day, qty)
        sold = np.zeros(N_DAYS, dtype=int)
        stock = np.zeros(N_DAYS, dtype=int)
        disruption_mult = disruptions[sup["supplier_id"]]

        for t in range(N_DAYS):
            # Receive deliveries scheduled for today.
            on_hand += sum(q for arr, q in pipeline if arr <= t)
            pipeline = [(arr, q) for arr, q in pipeline if arr > t]

            # Sell what we can; excess demand is lost (stockout).
            sold[t] = min(int(demand[t]), on_hand)
            on_hand -= sold[t]
            stock[t] = on_hand                                # end-of-day stock

            # Reorder if inventory position (on hand + on order) is low.
            position = on_hand + sum(q for _, q in pipeline)
            if position <= reorder_point:
                lead = rng.normal(lt_mean, lt_std) * disruption_mult[t]
                arrival = t + max(1, int(round(lead)))
                pipeline.append((arrival, int(order_up_to - position)))

        frames.append(pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "sku_id": p["sku_id"],
            "units_sold": sold,
            "promo_flag": promo_flag,
            "stock_on_hand": stock,
        }))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Data-quality issues
# --------------------------------------------------------------------------- #
def inject_data_issues(sales: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Corrupt ~ISSUE_RATE of rows so the cleaning step has real work to do.

    Issue mix: negative units_sold (returns/sensor glitches), missing units_sold,
    missing stock_on_hand, negative stock_on_hand (inventory-system sync errors),
    and exact duplicate rows (double-loaded batches).
    """
    sales = sales.copy()
    sales["units_sold"] = sales["units_sold"].astype("Int64")      # nullable ints
    sales["stock_on_hand"] = sales["stock_on_hand"].astype("Int64")

    n_issues = int(len(sales) * ISSUE_RATE)
    mix = {"neg_units": 0.25, "null_units": 0.20, "null_stock": 0.20,
           "neg_stock": 0.15, "duplicates": 0.20}
    counts = {k: int(n_issues * v) for k, v in mix.items()}

    # Distinct rows for the in-place corruptions so issues don't overlap.
    n_inplace = sum(v for k, v in counts.items() if k != "duplicates")
    picked = rng.choice(len(sales), size=n_inplace, replace=False)
    cursor = 0

    def take(n: int) -> np.ndarray:
        nonlocal cursor
        idx = picked[cursor:cursor + n]
        cursor += n
        return idx

    idx = take(counts["neg_units"])
    sales.loc[idx, "units_sold"] = -rng.integers(1, 8, size=len(idx))
    idx = take(counts["null_units"])
    sales.loc[idx, "units_sold"] = pd.NA
    idx = take(counts["null_stock"])
    sales.loc[idx, "stock_on_hand"] = pd.NA
    idx = take(counts["neg_stock"])
    sales.loc[idx, "stock_on_hand"] = -rng.integers(1, 30, size=len(idx))

    # Exact duplicate rows, inserted right after the original (stable sort).
    dup_idx = rng.choice(len(sales), size=counts["duplicates"], replace=False)
    sales["_order"] = np.arange(len(sales)) * 2.0
    dups = sales.iloc[dup_idx].copy()
    dups["_order"] += 1
    sales = (pd.concat([sales, dups])
             .sort_values("_order", kind="stable")
             .drop(columns="_order")
             .reset_index(drop=True))
    return sales, counts


# --------------------------------------------------------------------------- #
# SQLite output
# --------------------------------------------------------------------------- #
SCHEMA = """
DROP TABLE IF EXISTS daily_sales;
DROP TABLE IF EXISTS suppliers;
DROP TABLE IF EXISTS products;

CREATE TABLE products (
    sku_id                     TEXT PRIMARY KEY,
    category                   TEXT NOT NULL,
    unit_cost                  REAL NOT NULL,
    selling_price              REAL NOT NULL,
    holding_cost_per_day       REAL NOT NULL,
    stockout_penalty_per_unit  REAL NOT NULL
);

CREATE TABLE suppliers (
    supplier_id              TEXT NOT NULL,
    sku_id                   TEXT NOT NULL REFERENCES products(sku_id),
    base_lead_time_days      INTEGER NOT NULL,
    lead_time_std            REAL NOT NULL,
    expedited_shipping_cost  REAL NOT NULL,   -- per-unit surcharge
    PRIMARY KEY (supplier_id, sku_id)
);

-- Deliberately NO primary key / NOT NULL constraints here: the raw feed is
-- messy (duplicates, nulls), and the cleaning step is where that gets fixed.
CREATE TABLE daily_sales (
    date           TEXT NOT NULL,             -- ISO 8601, YYYY-MM-DD
    sku_id         TEXT NOT NULL,
    units_sold     INTEGER,
    promo_flag     INTEGER,
    stock_on_hand  INTEGER
);
CREATE INDEX idx_daily_sales_sku_date ON daily_sales (sku_id, date);
"""


def write_database(products: pd.DataFrame, suppliers: pd.DataFrame,
                   sales: pd.DataFrame, path: Path = DB_PATH) -> None:
    """(Re)create the database file and load all three tables."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA)
        for name, df in (("products", products), ("suppliers", suppliers),
                         ("daily_sales", sales)):
            df.to_sql(name, conn, if_exists="append", index=False)


def main() -> None:
    rng = np.random.default_rng(SEED)

    products = build_products(rng)
    suppliers = build_suppliers(products, rng)
    clean_sales = build_daily_sales(products, suppliers, rng)
    sales, issue_counts = inject_data_issues(clean_sales, rng)
    write_database(products, suppliers, sales)

    stockout_rate = (clean_sales["stock_on_hand"] == 0).mean()
    n_issues = sum(issue_counts.values())
    print(f"Wrote {DB_PATH}")
    print(f"  products:    {len(products):>6,} rows")
    print(f"  suppliers:   {len(suppliers):>6,} rows")
    print(f"  daily_sales: {len(sales):>6,} rows "
          f"({len(clean_sales):,} clean + {issue_counts['duplicates']} duplicates)")
    print(f"  injected issues: {n_issues} (~{n_issues / len(clean_sales):.1%}) -> {issue_counts}")
    print(f"  SKU-days ending out of stock: {stockout_rate:.1%}")


if __name__ == "__main__":
    main()
