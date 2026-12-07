# Supply Chain Inventory Risk & Stockout Cost Simulator

End-to-end project: synthetic supply-chain data -> cleaning -> demand forecasting
(scikit-learn / LightGBM) -> Monte Carlo stockout-risk and cost simulation -> dashboard.

**Live Demo:** https://supply-chain-risk-simulator.streamlit.app | **GitHub:** https://github.com/eliastarraf86-prog/supply-chain-risk-simulator

## Project status
- [x] Synthetic data generator (`src/generate_data.py`)
- [ ] Data cleaning (`src/cleaning.py`)
- [ ] Feature engineering + forecasting (`src/features.py`, `src/forecast.py`)
- [ ] Stockout cost simulation (`src/simulate.py`)
- [ ] Streamlit dashboard (`app/streamlit_app.py`)

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/generate_data.py      # builds data/supply_chain.db
python -m pytest -q              # smoke tests
```

## Data model (`data/supply_chain.db`)
| Table | Grain | Key columns |
|---|---|---|
| `products` | 1 row per SKU (25) | `sku_id`, `unit_cost`, `selling_price`, `holding_cost_per_day`, `stockout_penalty_per_unit` |
| `suppliers` | 1 row per supplier-SKU pair | `base_lead_time_days`, `lead_time_std`, `expedited_shipping_cost` (per unit) |
| `daily_sales` | 1 row per SKU per day (730 days) | `units_sold`, `promo_flag`, `stock_on_hand` (end of day) |

### How the data is generated
- **Demand:** base level x trend x weekly pattern x annual seasonality x holiday spikes (Black Friday, Christmas, Valentine's, back-to-school) x promo lift, with over-dispersed (gamma-Poisson) noise.
- **Inventory:** each SKU follows an (s, S) reorder policy fed by its primary supplier. `units_sold` is capped by available stock, so stockouts are visible in the data (censored demand).
- **Supply risk:** random lead times plus 2-6 week supplier disruptions (1.5x-3x lead time) shared across all SKUs of a supplier.
- **Deliberate data issues (~2% of `daily_sales`):** negative and null `units_sold`, null and negative `stock_on_hand`, exact duplicate rows. These are the target of the cleaning step.

Everything is seeded (`SEED = 42`), so results are reproducible.
