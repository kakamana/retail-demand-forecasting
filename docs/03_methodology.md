# Methodology - Retail Demand Forecasting

Three layers: a **bottom-up LightGBM** with lag features, an **ETS fallback** for cells where the LightGBM is starved or over-parametric, and a **hierarchical reconciliation** that produces a single coherent forecast across SKU x store, SKU x region, and SKU levels.

---

## 1. Lag features

For each (SKU, store) cell, build:
- `lag_1, lag_7, lag_14, lag_28` - historical sales lags
- `rmean_7` - rolling-7 mean
- `rstd_7` - rolling-7 std
- `dow` - day of week (0..6)
- `is_weekend` - 1 if Fri/Sat in the UAE calendar
- `holiday` - 1 if holiday
- `promo` - 1 if promotional
- `price`, `price_ratio` - price and price/median ratio

All lag features computed strictly on past observations - no leakage.

## 2. LightGBM model

One global model across all (SKU, store) cells, with `sku_id`, `store_id` and `region` as categorical features. Objective: `regression_l1` (MAE on units). Early stopping on validation WMAPE.

We use the **direct multi-step** approach: at inference time, we recursively apply the model 14 times, feeding each predicted value back as the lag-1 of the next step. To stabilise the recursion we cap predictions at 0 and at 5x the historical max for the cell.

## 3. ETS fallback

For cells with fewer than 28 historical observations or where LightGBM WMAPE over the validation period > 60%, we replace the cell's forecast with a `statsmodels.tsa.ExponentialSmoothing` model (additive trend, additive 7-day seasonal, no damping).

## 4. Prediction intervals

For each cell we compute the residual standard deviation $\sigma$ on the validation period, then issue a 90% interval as

$$ \hat y \pm 1.645 \cdot \sigma. $$

A simple but well-calibrated approach for short-horizon retail.

## 5. Hierarchical reconciliation

Define the summing matrix $S$ that maps the bottom-level forecasts $\hat y_b$ to all higher levels:

$$ \hat y_{\text{full}} = S \hat y_b. $$

When we also produce direct forecasts at higher levels (SKU x region, SKU), they will not generally agree with the bottom-up sum. We minimise the sum of squared deviations subject to coherence,

$$ \tilde y_b = (S^\top S)^{-1} S^\top \hat y_{\text{full}}, $$

which is the **OLS reconciliation** of Hyndman et al. We use a structural variant (`min_trace` with diagonal $W$) for ease of implementation.

In this project we ship the **bottom-up** estimator first - by construction it is coherent because we build higher-level forecasts as sums - and document how to swap in MinT when separate top-level estimators exist.

## 6. Cross-validation

Time-series split. Last 14 days held out as test. The previous 14 days act as validation for early stopping and residual sigma estimation. Earlier days are training.

## 7. Evaluation metrics

| Level | Primary | Secondary |
|---|---|---|
| SKU x store | WMAPE | MAPE, RMSE |
| SKU | MASE | WMAPE |
| SKU x region | WMAPE | coherence error |
| Interval | 90% coverage | mean width |

## 8. References

- Hyndman, Ahmed, Athanasopoulos, Shang, *Optimal combination forecasts for hierarchical time series*, 2011.
- Wickramasuriya, Athanasopoulos, Hyndman, *Optimal Forecast Reconciliation for Hierarchical Time Series Through Trace Minimisation*, 2018.
- Januschowski et al., *Criteria for classifying forecasting methods*, IJF 2020.
