"""
Supply Chain Inventory Risk & Stockout Cost Simulator - Streamlit dashboard.

Run with:  streamlit run app/streamlit_app.py

Two modes (sidebar):
  1. Demo Mode (default)       - reads the pre-built data/supply_chain.db (read-only)
                                 and data/simulation_results.csv
  2. Upload Your Own Data Mode - visitor uploads a CSV, maps columns, and the whole
                                 pipeline (features -> P50/P80/P95 forecasts -> Monte Carlo)
                                 runs in memory. The repo's database is never written to.
"""
from __future__ import annotations

import hashlib
import sqlite3
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import upload_pipeline as up  # noqa: E402

DB_PATH = ROOT / "data" / "supply_chain.db"
RESULTS_PATH = ROOT / "data" / "simulation_results.csv"
MAX_UPLOAD_SKUS = 100

st.set_page_config(page_title="Inventory Risk Simulator", page_icon="📦", layout="wide")

# --------------------------------------------------------------------------- #
# Canonical schemas used by every chart (both modes are normalised to these)
# --------------------------------------------------------------------------- #
COST_COLS = ["holding_cost", "stockout_cost", "expedited_cost"]
RESULT_ALIASES = {
    "sku_id": ["sku_id", "sku"],
    "category": ["category", "product_category"],
    "policy": ["policy", "policy_name", "strategy"],
    "holding_cost": ["holding_cost", "avg_holding_cost", "mean_holding_cost"],
    "stockout_cost": ["stockout_cost", "avg_stockout_cost", "mean_stockout_cost"],
    "expedited_cost": ["expedited_cost", "avg_expedited_cost", "mean_expedited_cost"],
    "total_cost": ["total_cost", "avg_total_cost", "mean_total_cost"],
    "p95_total_cost": ["p95_total_cost", "p95_cost", "total_cost_p95", "tail_cost_p95"],
    "fill_rate": ["fill_rate", "avg_fill_rate", "mean_fill_rate"],
    "in_stock_days_pct": ["in_stock_days_pct", "in_stock_days", "in_stock_rate", "in_stock_pct"],
}


def normalize_results(df: pd.DataFrame, categories: pd.DataFrame | None = None) -> pd.DataFrame:
    """Map simulation_results.csv onto the canonical columns and aggregate to one row per SKU x policy."""
    lower = {c.lower(): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    for canon, aliases in RESULT_ALIASES.items():
        for a in aliases:
            if a in lower:
                out[canon] = df[lower[a]]
                break
    if "sku_id" not in out or "policy" not in out:
        raise ValueError("simulation_results.csv needs at least `sku_id` and `policy` columns.")

    if "category" not in out:
        if categories is not None and "category" in categories:
            out = out.merge(categories[["sku_id", "category"]], on="sku_id", how="left")
        out["category"] = out.get("category", pd.Series("All", index=out.index)).fillna("Unknown")
    if "total_cost" not in out:
        out["total_cost"] = out[[c for c in COST_COLS if c in out]].sum(axis=1)
    for c in COST_COLS:
        if c not in out:
            out[c] = 0.0
    if "p95_total_cost" not in out:
        out["p95_total_cost"] = out["total_cost"]
    for c in ("fill_rate", "in_stock_days_pct"):
        if c not in out:
            out[c] = np.nan

    # If the CSV holds one row per Monte Carlo run, collapse to SKU x policy
    num = [c for c in out.columns if c not in ("sku_id", "category", "policy")]
    agg = {c: "mean" for c in num}
    out = out.groupby(["sku_id", "category", "policy"], as_index=False).agg(agg)
    return out


# --------------------------------------------------------------------------- #
# Demo data (read-only)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading demo data...")
def load_demo(db_mtime: float, csv_mtime: float):
    # Open the DB read-only so nothing in this app can modify it
    con = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        forecast = pd.read_sql("SELECT * FROM forecast_predictions", con, parse_dates=["date"])
        try:
            products = pd.read_sql("SELECT * FROM products", con)
        except Exception:
            products = None
    finally:
        con.close()
    results = normalize_results(pd.read_csv(RESULTS_PATH), products)
    if products is not None and "category" in products:
        forecast = forecast.merge(products[["sku_id", "category"]], on="sku_id", how="left")
    else:
        forecast["category"] = "All"
    return forecast, results


# --------------------------------------------------------------------------- #
# Shared dashboard (identical for Demo and Upload modes)
# --------------------------------------------------------------------------- #
def find_naive(policies) -> str | None:
    return next((p for p in policies if "naive" in p.lower()), None)


def render_dashboard(results: pd.DataFrame, forecast: pd.DataFrame, show_fold_filter: bool):
    # ---- filters (sidebar) ----
    st.sidebar.markdown("---")
    st.sidebar.subheader("Filters")
    cats = sorted(results["category"].dropna().unique())
    sel_cats = st.sidebar.multiselect("Category", cats, default=cats)
    sku_pool = sorted(results.loc[results["category"].isin(sel_cats), "sku_id"].unique())
    sel_skus = st.sidebar.multiselect("SKU", sku_pool, default=sku_pool)

    res = results[results["sku_id"].isin(sel_skus)]
    fc = forecast[forecast["sku_id"].isin(sel_skus)]
    if show_fold_filter and "fold" in fc and fc["fold"].nunique() > 1:
        folds = sorted(fc["fold"].unique())
        sel_folds = st.sidebar.multiselect("Forecast fold", folds, default=folds)
        fc = fc[fc["fold"].isin(sel_folds)]

    if res.empty:
        st.warning("No data for the current filters. Select at least one category and SKU.")
        return

    # ---- policy-level KPIs ----
    st.subheader("Policy comparison")
    by_policy = res.groupby("policy").agg(
        holding_cost=("holding_cost", "sum"),
        stockout_cost=("stockout_cost", "sum"),
        expedited_cost=("expedited_cost", "sum"),
        total_cost=("total_cost", "sum"),
        p95_total_cost=("p95_total_cost", "sum"),
        fill_rate=("fill_rate", "mean"),
        in_stock_days_pct=("in_stock_days_pct", "mean"),
    )
    naive = find_naive(by_policy.index)
    if naive:
        by_policy["savings_vs_naive_pct"] = (1 - by_policy["total_cost"] / by_policy.loc[naive, "total_cost"]) * 100
    by_policy = by_policy.sort_values("total_cost", ascending=False)

    cols = st.columns(len(by_policy))
    for col, (name, row) in zip(cols, by_policy.iterrows()):
        with col:
            delta = None
            if naive and name != naive:
                delta = f"{row['savings_vs_naive_pct']:+.1f}% vs Naive"
            st.metric(name, f"${row['total_cost']:,.0f}", delta=delta)
            fr = "n/a" if pd.isna(row["fill_rate"]) else f"{row['fill_rate'] * 100:.1f}%"
            st.caption(f"Fill rate {fr}  |  P95 tail ${row['p95_total_cost']:,.0f}")
    st.caption("Total cost is the sum of per-SKU mean simulated costs. P95 tail is the sum of per-SKU 95th-percentile costs.")

    table = by_policy.reset_index().rename(columns={
        "policy": "Policy", "holding_cost": "Holding", "stockout_cost": "Stockout",
        "expedited_cost": "Expedited", "total_cost": "Total", "p95_total_cost": "P95 total",
        "fill_rate": "Fill rate", "in_stock_days_pct": "In-stock days",
        "savings_vs_naive_pct": "Savings vs Naive %",
    })
    fmt = {c: "${:,.0f}" for c in ["Holding", "Stockout", "Expedited", "Total", "P95 total"] if c in table}
    fmt.update({c: "{:.1%}" for c in ["Fill rate", "In-stock days"]})
    if "Savings vs Naive %" in table:
        fmt["Savings vs Naive %"] = "{:+.1f}%"
    st.dataframe(table.style.format(fmt, na_rep="n/a"), use_container_width=True, hide_index=True)

    # ---- charts ----
    left, right = st.columns(2)
    with left:
        st.markdown("**Cost breakdown by policy**")
        long = by_policy.reset_index().melt(
            id_vars="policy", value_vars=COST_COLS, var_name="component", value_name="cost")
        st.altair_chart(
            alt.Chart(long).mark_bar().encode(
                x=alt.X("policy:N", title=None, sort=list(by_policy.index)),
                y=alt.Y("cost:Q", title="Cost ($)"),
                color=alt.Color("component:N", title="Component"),
                tooltip=["policy", "component", alt.Tooltip("cost:Q", format=",.0f")],
            ).properties(height=320),
            use_container_width=True,
        )
    with right:
        st.markdown("**Cost vs service level (per SKU)**")
        sc = res.dropna(subset=["fill_rate"])
        if sc.empty:
            st.info("No fill-rate data available.")
        else:
            st.altair_chart(
                alt.Chart(sc).mark_circle(size=70, opacity=0.7).encode(
                    x=alt.X("fill_rate:Q", title="Fill rate", axis=alt.Axis(format="%"),
                            scale=alt.Scale(zero=False)),
                    y=alt.Y("total_cost:Q", title="Total cost ($)"),
                    color=alt.Color("policy:N", title="Policy"),
                    tooltip=["sku_id", "policy", alt.Tooltip("total_cost:Q", format=",.0f"),
                             alt.Tooltip("fill_rate:Q", format=".1%")],
                ).properties(height=320).interactive(),
                use_container_width=True,
            )

    st.markdown("**SKU comparison (top 15 by total cost)**")
    top = res.groupby("sku_id")["total_cost"].sum().nlargest(15).index
    st.altair_chart(
        alt.Chart(res[res["sku_id"].isin(top)]).mark_bar().encode(
            x=alt.X("sku_id:N", title=None, sort=list(top)),
            xOffset="policy:N",
            y=alt.Y("total_cost:Q", title="Total cost ($)"),
            color=alt.Color("policy:N", title="Policy"),
            tooltip=["sku_id", "policy", alt.Tooltip("total_cost:Q", format=",.0f")],
        ).properties(height=320),
        use_container_width=True,
    )

    if res["category"].nunique() > 1:
        st.markdown("**Category comparison**")
        cat = res.groupby(["category", "policy"], as_index=False)["total_cost"].sum()
        st.altair_chart(
            alt.Chart(cat).mark_bar().encode(
                x=alt.X("category:N", title=None),
                xOffset="policy:N",
                y=alt.Y("total_cost:Q", title="Total cost ($)"),
                color=alt.Color("policy:N", title="Policy"),
                tooltip=["category", "policy", alt.Tooltip("total_cost:Q", format=",.0f")],
            ).properties(height=300),
            use_container_width=True,
        )

    # ---- forecast band ----
    st.subheader("Demand vs quantile forecast")
    if fc.empty:
        st.info("No forecast rows for the current filters.")
        return
    sku = st.selectbox("SKU to inspect", sorted(fc["sku_id"].unique()))
    one = fc[fc["sku_id"] == sku].sort_values("date")
    base = alt.Chart(one).encode(x=alt.X("date:T", title="Date"))
    if "fold" in one:  # keep separate folds from being joined across date gaps
        base = base.encode(detail="fold:N")
    band95 = base.mark_area(opacity=0.18, color="#4c78a8").encode(y=alt.Y("pred_p50:Q", title="Units"), y2="pred_p95:Q")
    band80 = base.mark_area(opacity=0.30, color="#4c78a8").encode(y="pred_p50:Q", y2="pred_p80:Q")
    p50 = base.mark_line(strokeDash=[5, 3], color="#4c78a8").encode(y="pred_p50:Q")
    actual = base.mark_line(point=True, color="#e45756").encode(
        y="actual_demand:Q", tooltip=["date:T", "actual_demand:Q", alt.Tooltip("pred_p50:Q", format=".1f"),
                                       alt.Tooltip("pred_p80:Q", format=".1f"), alt.Tooltip("pred_p95:Q", format=".1f")])
    st.altair_chart((band95 + band80 + p50 + actual).properties(height=360).interactive(), use_container_width=True)
    st.caption("Red = actual demand. Dashed blue = P50. Light band = P50 to P80, wider band = up to P95.")
    cover80 = (one["actual_demand"] <= one["pred_p80"]).mean()
    cover95 = (one["actual_demand"] <= one["pred_p95"]).mean()
    st.caption(f"Actual demand fell at or below P80 on {cover80:.0%} of days and at or below P95 on {cover95:.0%} (targets: 80% / 95%).")


# --------------------------------------------------------------------------- #
# Upload mode helpers
# --------------------------------------------------------------------------- #
def guess_column(columns, target):
    """Pick a sensible default for a schema column from the user's headers."""
    synonyms = {
        "date": ["date", "day", "order_date", "ds", "timestamp"],
        "sku_id": ["sku_id", "sku", "product_id", "item_id", "item", "product"],
        "units_sold": ["units_sold", "units", "quantity", "qty", "demand", "sales", "y"],
    }
    names = {c.lower().strip(): c for c in columns}
    for cand in synonyms.get(target, [target]):
        if cand in names:
            return names[cand]
    return None


def render_upload_mode():
    st.title("📦 Upload Your Own Data")
    st.write(
        "Upload a daily sales CSV, map your columns, and the app will clean it, engineer features, "
        "train P50 / P80 / P95 quantile forecasts and run the Monte Carlo cost simulation entirely in memory. "
        "Your data is not saved and the repo's database is never touched."
    )

    st.download_button(
        "⬇️ Download Sample CSV Template",
        data=up.sample_template_df().to_csv(index=False).encode("utf-8"),
        file_name="supply_chain_template.csv",
        mime="text/csv",
        help="Two SKUs x 60 days with all 10 expected columns.",
    )
    with st.expander("Expected columns"):
        st.markdown(
            "**Required:** `date`, `sku_id`, `units_sold`  \n"
            "**Optional** (defaults used if missing): "
            + ", ".join(f"`{c}` (default {up.OPTIONAL_DEFAULTS[c]})" for c in up.OPTIONAL_COLUMNS)
            + f"  \nEach SKU needs at least **{up.MIN_HISTORY_DAYS} days** of history."
        )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV (or download the template above) to get started.")
        return
    try:
        raw = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read that file as CSV: {e}")
        return
    if raw.empty:
        st.error("The uploaded file has no rows.")
        return
    file_sig = hashlib.md5(pd.util.hash_pandas_object(raw, index=False).values.tobytes()).hexdigest()

    st.subheader("1. Map your columns")
    st.dataframe(raw.head(5), use_container_width=True, hide_index=True)
    cols = list(raw.columns)
    NONE = "(not in my file - use default)"
    mapping: dict[str, str | None] = {}

    c1, c2, c3 = st.columns(3)
    for box, target in zip((c1, c2, c3), up.REQUIRED_COLUMNS):
        guess = guess_column(cols, target)
        idx = cols.index(guess) if guess in cols else 0
        with box:
            mapping[target] = st.selectbox(f"{target} (required)", cols, index=idx, key=f"map_{target}")

    opt_cols = st.columns(4)
    for i, target in enumerate(up.OPTIONAL_COLUMNS):
        options = [NONE] + cols
        guess = guess_column(cols, target)
        idx = options.index(guess) if guess in options else 0
        with opt_cols[i % 4]:
            choice = st.selectbox(target, options, index=idx, key=f"map_{target}")
        mapping[target] = None if choice == NONE else choice

    required_choices = [mapping[c] for c in up.REQUIRED_COLUMNS]
    if len(set(required_choices)) < 3:
        st.error("Date, SKU and units sold must each be mapped to a different column.")
        return

    try:
        clean, report = up.standardize_upload(raw, mapping)
    except ValueError as e:
        st.error(str(e))
        return
    if clean.empty:
        st.error("No valid rows remain after cleaning. Check that the date column parses as dates and units are numeric.")
        return

    with st.expander("Cleaning summary", expanded=False):
        st.json(report)
    if report["defaults_used"]:
        st.info("Using default values for: " + ", ".join(f"`{c}`" for c in report["defaults_used"]))

    st.subheader("2. Check history")
    ok_df, summary = up.check_history(clean)
    bad = summary[~summary["ok"]]
    if not bad.empty:
        st.warning(
            f"{len(bad)} of {len(summary)} SKU(s) have fewer than {up.MIN_HISTORY_DAYS} days of history and will be skipped. "
            f"The 28-day rolling features and a hold-out test window need at least {up.MIN_HISTORY_DAYS} days per SKU."
        )
        st.dataframe(
            bad[["sku_id", "days_of_history"]].rename(columns={"days_of_history": "Days of history"}),
            use_container_width=True, hide_index=True,
        )
    if ok_df.empty:
        st.error(f"No SKU has {up.MIN_HISTORY_DAYS}+ days of history, so nothing can be modelled. Please upload longer history.")
        return
    n_ok = ok_df["sku_id"].nunique()
    if n_ok > MAX_UPLOAD_SKUS:
        st.warning(f"To keep the demo fast, only the first {MAX_UPLOAD_SKUS} of {n_ok} valid SKUs will be analysed.")
        keep = sorted(ok_df["sku_id"].unique())[:MAX_UPLOAD_SKUS]
        ok_df = ok_df[ok_df["sku_id"].isin(keep)]
        n_ok = MAX_UPLOAD_SKUS
    st.success(f"{n_ok} SKU(s) ready to analyse.")

    st.subheader("3. Run")
    p1, p2, p3 = st.columns(3)
    n_runs = p1.slider("Monte Carlo runs per SKU/policy", 100, 1000, 300, step=100)
    disruption = p2.slider("Lead-time disruption multiplier", 0.5, 3.0, 1.0, step=0.25)
    buffer_pct = p3.slider("Static buffer for P50 policy", 0, 50, 20, step=5, format="%d%%") / 100

    params_sig = (file_sig, tuple(sorted(mapping.items(), key=lambda kv: kv[0])), n_runs, disruption, buffer_pct)
    if st.button("Run forecast & simulation", type="primary"):
        bar = st.progress(0.0, text="Building features, training forecasts, simulating...")
        try:
            forecast, results, info = up.run_full_pipeline(
                ok_df, n_runs=n_runs, disruption_mult=disruption, buffer_pct=buffer_pct,
                progress=lambda x: bar.progress(min(float(x), 1.0)),
            )
        except Exception as e:  # surface a friendly message instead of a stack trace
            bar.empty()
            st.error(f"The analysis could not be completed: {e}")
            return
        bar.empty()
        st.session_state["upload_out"] = {"sig": params_sig, "forecast": forecast, "results": results, "info": info}

    out = st.session_state.get("upload_out")
    if not out or out["sig"] != params_sig:
        if out:
            st.info("Settings or data changed since the last run. Click **Run forecast & simulation** to refresh.")
        return

    forecast, results, info = out["forecast"], out["results"], out["info"]
    st.markdown("---")
    st.title("Results")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Hold-out window", f"{info['test_days']} days")
    m2.metric("P50 MAE", f"{info['mae_p50']:.1f}", delta=f"{info['mae_p50'] - info['mae_seasonal_naive']:+.1f} vs seasonal naive", delta_color="inverse")
    m3.metric("P80 coverage", f"{info['coverage_p80']:.0%}")
    m4.metric("P95 coverage", f"{info['coverage_p95']:.0%}")
    if info.get("filled_missing_days"):
        st.caption(f"{info['filled_missing_days']} missing calendar day(s) were filled with 0 units sold.")
    if info["train_rows"] < 100:
        st.caption("Small training set: forecasts are lightweight and quantile coverage can be noisy on short histories.")

    st.download_button(
        "⬇️ Download Forecast & Simulation Results (CSV)",
        data=up.combine_for_download(forecast, results).to_csv(index=False).encode("utf-8"),
        file_name="forecast_and_simulation_results.csv",
        mime="text/csv",
        help="Rows tagged result_type = forecast (per SKU/day) or simulation (per SKU/policy).",
    )
    render_dashboard(results, forecast, show_fold_filter=False)


# --------------------------------------------------------------------------- #
# Demo mode
# --------------------------------------------------------------------------- #
def render_demo_mode():
    st.title("📦 Supply Chain Inventory Risk & Stockout Cost Simulator")
    st.write("Demo mode: 25 synthetic SKUs, 730 days of history, quantile forecasts and Monte Carlo simulation of three inventory policies.")
    missing = [p for p in (DB_PATH, RESULTS_PATH) if not p.exists()]
    if missing:
        st.error(
            "Missing demo files: " + ", ".join(str(p.relative_to(ROOT)) for p in missing)
            + ". Run `python src/generate_data.py`, `python src/etl_features.py`, `python src/forecast.py` "
              "and `python src/simulate.py` first."
        )
        return
    try:
        forecast, results = load_demo(DB_PATH.stat().st_mtime, RESULTS_PATH.stat().st_mtime)
    except Exception as e:
        st.error(f"Could not load the demo data: {e}")
        return
    render_dashboard(results, forecast, show_fold_filter=True)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
st.sidebar.title("Mode")
DEMO, UPLOAD = "Demo Mode", "Upload Your Own Data"
mode = st.sidebar.radio("Choose how to explore", [DEMO, UPLOAD], index=0,
                        help="Demo uses the pre-built database. Upload runs the pipeline on your CSV in memory.")

if mode == DEMO:
    render_demo_mode()
else:
    render_upload_mode()