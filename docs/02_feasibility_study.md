# Feasibility Study - Retail Demand Forecasting

## 1. Data feasibility
- **Source:** synthetic generator at `src/retail_demand/data.py` (105,000 rows = 50 SKUs x 30 stores x 70 days).
- **Schema:** `sku_id, store_id, date, sales_units, price, promo, holiday, weekday`.
- **Calendar:** consecutive 70 days; 4 holidays; weekly seasonality (lift on Fri/Sat).
- **Region join:** stores T-01..T-10 = North, T-11..T-20 = Central, T-21..T-30 = South. Used for hierarchical reconciliation.

## 2. Technical feasibility
- **Algorithmic shortlist**
  - Naive baseline: last-7-day mean
  - ETS via `statsmodels.tsa.holtwinters` per (SKU, store)
  - LightGBM with lag1/7/14/28 + rolling-mean(7) + day-of-week + holiday + promo + price
  - Hierarchical reconciliation via custom OLS-style projection
- **Compute:** 1 CPU; LightGBM training under 60 seconds on 70k rows; ETS fallback batched.

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1x small CPU container | ~$8 |
| Storage | ~$1 |
| **Total** | **~$9 / mo** |

**Value:** Replenishment forecast accuracy gains of ~5 pts WMAPE typically reduce safety-stock by 10-15% across SKUs.

## 4. Operational feasibility
- **Retraining:** weekly. Trigger on rolling 14-day WMAPE drift > 5 pts.
- **Monitoring:** WMAPE per SKU x store; interval coverage per SKU; coherence error per region.

## 5. Ethical / legal feasibility
- No personal data; only aggregated sales counts. No ethical concerns at the model level.

## 6. Recommendation
**Go.** LightGBM with lag features is the standard 2020+ retail-forecasting pattern; ETS handles low-volume cells; reconciliation gives a single coherent answer across the hierarchy.
