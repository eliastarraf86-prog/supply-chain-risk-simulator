"""Smoke tests for the synthetic data generator."""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import generate_data as gd  # noqa: E402


def _count(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_database_is_built_and_populated(tmp_path):
    db = tmp_path / "test.db"
    import numpy as np
    rng = np.random.default_rng(1)
    products = gd.build_products(rng)
    suppliers = gd.build_suppliers(products, rng)
    sales, _ = gd.inject_data_issues(gd.build_daily_sales(products, suppliers, rng), rng)
    gd.write_database(products, suppliers, sales, path=db)

    with sqlite3.connect(db) as conn:
        assert _count(conn, "products") == gd.N_SKUS
        assert _count(conn, "suppliers") >= gd.N_SKUS
        assert _count(conn, "daily_sales") >= gd.N_SKUS * gd.N_DAYS
        n_dates = conn.execute("SELECT COUNT(DISTINCT date) FROM daily_sales").fetchone()[0]
        assert n_dates == gd.N_DAYS


def test_issues_are_present_but_small(tmp_path):
    import numpy as np
    rng = np.random.default_rng(2)
    products = gd.build_products(rng)
    suppliers = gd.build_suppliers(products, rng)
    clean = gd.build_daily_sales(products, suppliers, rng)
    dirty, counts = gd.inject_data_issues(clean, rng)
    assert 0.015 < sum(counts.values()) / len(clean) < 0.025
    assert dirty.duplicated().sum() >= counts["duplicates"]
    assert (dirty["units_sold"] < 0).sum() > 0
