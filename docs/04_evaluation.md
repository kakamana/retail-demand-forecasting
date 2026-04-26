# Evaluation Plan - Retail Demand Forecasting

## 1. Held-out test
Last 14 days of the panel.

## 2. Per-level scorecard
| Level | Metric | Target |
|---|---|---|
| SKU x store | WMAPE | <= 22% |
| SKU | MASE | <= 0.85 |
| SKU x region | WMAPE | <= 18% |
| Total | WMAPE | <= 12% |

## 3. Interval evaluation
- 90% empirical coverage in [0.85, 0.95] across SKU x store cells.
- Mean interval width vs naive baseline.

## 4. Coherence error
After reconciliation, the residual sum-of-squares between top-down and bottom-up forecasts must be < 1e-3 of total volume.

## 5. Slice analysis
- By region (3 levels)
- By weekday (Mon-Sun)
- By promo / non-promo days
- By holiday / non-holiday days

## 6. Cold-start audit
For SKU x store cells with < 28 days of history, compare LightGBM vs ETS-fallback WMAPE. Pick the threshold automatically per cell.

## 7. Stability
- Bootstrap 50 panels by re-sampling weeks; record WMAPE distribution per SKU x store.

## 8. Deployment readiness
- [ ] WMAPE @ SKU x store meets target
- [ ] 90% coverage in target band
- [ ] Coherence error < 1e-3
- [ ] /forecast endpoint returns history + forecast + lower + upper
- [ ] Model card populated
