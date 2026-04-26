# Data Card - Retail Demand Forecasting

## Dataset
- **Source:** synthetic generator at `src/retail_demand/data.py`.
- **Rows:** 105,000 (50 SKUs x 30 stores x 70 days). Deterministic, seed=42.
- **License:** MIT.

## Schema

| Field | Type | Description |
|---|---|---|
| sku_id | str | `S-001` ... `S-050` |
| store_id | str | `T-01` ... `T-30` |
| region | str | North / Central / South (derived from store_id) |
| date | date | 70 consecutive days |
| sales_units | int | Demand for the SKU x store x day |
| price | float | Shelf price |
| promo | int | 0 / 1 |
| holiday | int | 0 / 1 |
| weekday | int | 0 = Mon ... 6 = Sun |

## Generation rules
- Each SKU has a baseline demand drawn from U(8, 60) and a price-elasticity around -1.0.
- Weekly seasonality: Friday +20%, Saturday +30%, Sunday +10%, weekdays flat.
- Holidays add +25% lift; promos add +20% lift on top of any price discount effect.
- Trend: each SKU drifts +/- 5% over the 70-day window.

## Splits
- Train: days 1..56
- Validation: days 57..70 (used for early stopping + sigma)
- Test: days 71..84 (the forecast horizon, generated separately so we can compare to ground truth)

In the released parquet we keep days 1..70 only and treat the last 14 as test.

## Reproducing
```bash
python -m retail_demand.data
```
Outputs:
- `data/processed/panel.parquet`
- `data/processed/panel_train.parquet`, `panel_test.parquet`
- `data/processed/region_map.parquet`
