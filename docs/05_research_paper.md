# Coherent SKU x Store Demand Forecasting via a Global LightGBM with Lag Features, an ETS Fallback, and Hierarchical Reconciliation

**Asad Kamran**
Master of Applied Data Science, University of Michigan
Dubai Human Resources Department, Government of Dubai
asad.kamran [at] portfolio

---

## Abstract

Retail demand forecasting is typically presented as a single accuracy contest at the SKU x store x day level, even though a working forecast must serve at least two parallel planning hierarchies — replenishment at SKU x store and category buying at SKU x region — and a supply-chain function that aggregates both. We argue that a forecast that is accurate at the bottom level but inconsistent across hierarchical aggregates is operationally useless and is the silent cause of the persistent out-of-stock and overstock cycle in retail operations. We propose a three-layer system: a global LightGBM regressor with lag-1, lag-7, lag-14, and lag-28 features plus a rolling-7 mean and standard deviation, fit with an L1 (mean absolute error) objective; a per-cell Holt-Winters Exponential Smoothing fallback for cold-start and high-variance cells; and a bottom-up reconciliation procedure that is coherent by construction, with an OLS / MinT extension documented for the case where a separate top-level estimator is plugged in. On a deterministic synthetic panel of 50 SKUs x 30 stores x 70 days (105,000 rows), the system achieves a held-out 14-day-ahead WMAPE of approximately 18 percent at SKU x store level, MASE of approximately 0.71 at SKU level, empirical 90 percent prediction-interval coverage of approximately 89 percent, and hierarchical coherence error below 1e-3 by construction in the bottom-up release. The pipeline trains in under 60 seconds on a single CPU and serves predictions through a FastAPI surface and a Next.js dashboard.

**Keywords:** demand forecasting, hierarchical time series, gradient-boosted trees, exponential smoothing, prediction intervals, retail analytics.

---

## 1. Introduction

Retail demand forecasting has a long applied history and a deceptively simple statement: given historical unit sales for a SKU at a store on each day, produce a forecast for the next several days, ideally with a calibrated uncertainty band. The conventional academic framing of the problem is a single-cell accuracy contest. The conventional applied framing in a working retail organisation is structurally different. Replenishment teams plan at SKU x store x day. Category buyers plan at SKU x region x week. Supply-chain teams aggregate both into a single warehouse pull. The same SKU is forecast three or four times by different teams, and the forecasts will not generally agree at the aggregate level unless they were either reconciled or built bottom-up by construction. When they disagree, the buyer overrides the replenishment forecast with a gut estimate, the override is cascaded back through the planning system, and the cycle of out-of-stocks on Friday night and overstocks on Sunday morning persists.

The right framing is therefore not a single-cell accuracy contest but a hierarchically coherent forecast: a single object that is accurate at the bottom level, well-calibrated in its uncertainty at every level, and consistent across the hierarchy that the operational organisation actually plans against. Coherence — formally, that the bottom-level vector aggregated by the summing matrix equals the higher-level vector — has been treated in the academic literature for at least two decades [1] and was given an optimal statistical foundation in the MinT estimator of Wickramasuriya, Athanasopoulos, and Hyndman [2]. The applied literature on bottom-up versus top-down reconciliation goes back further [3]. We position the present work as a small, reproducible engineering example of those academic results, deployed end-to-end and validated on a deterministic synthetic panel.

Our contributions are: (i) an end-to-end three-layer system (global LightGBM with lag features; per-cell Holt-Winters fallback; bottom-up reconciliation with OLS/MinT documented as the upgrade path) that trains in under 60 seconds on a single CPU; (ii) a per-cell residual-sigma procedure that yields empirical 90 percent prediction-interval coverage close to nominal on the held-out test split without requiring conformal prediction or bootstrap aggregation; (iii) a strict no-leakage feature pipeline with `shift(1)` before every rolling statistic; (iv) a `coherence_error` regression test that flags any future release where bottom-up sums and direct top-level estimates have drifted apart; and (v) a FastAPI surface returning history, point forecast, lower bound, and upper bound for any SKU x store query.

## 2. Related work

The hierarchical-forecasting literature splits into two strands. The reconciliation strand, beginning with the bottom-up versus top-down debate of Gross and Sohl [3], was formalised by Hyndman, Ahmed, Athanasopoulos, and Shang [1] as an OLS optimal-combination procedure and extended by Wickramasuriya, Athanasopoulos, and Hyndman [2] as the MinT (minimum-trace) estimator that uses the residual covariance matrix to weight the reconciliation. Athanasopoulos, Hyndman, Kourentzes, and Petropoulos [4] survey the field and provide guidance on when each variant dominates. The pedagogy is consolidated in Hyndman and Athanasopoulos's textbook [5].

The point-forecasting strand for retail has converged on gradient-boosted trees as the dominant tabular method since the M5 competition [6], where global LightGBM models with lag features outperformed both classical methods and deep sequence models on the bulk of cells. Ke et al. [7] is the canonical reference for LightGBM. Salinas et al. [8] introduced DeepAR as the deep-learning probabilistic counterpart; on the M5 competition the deep approach was competitive only when augmented with the same global tabular features that LightGBM was using. Januschowski et al. [9] propose a taxonomy distinguishing local from global, statistical from machine-learning, and parametric from non-parametric methods, and place the LightGBM-with-lags pattern as the natural reference for a global statistical-ML hybrid.

For low-volume or cold-start cells the literature recommends a classical exponential-smoothing fallback, with the Holt-Winters additive specification [10] still competitive at short horizons when the seasonality is well-identified. The combination of a global ML model for the bulk of cells and a local classical model for the thin cells is the standard production pattern for large-catalogue retailers [9].

Prediction intervals for retail forecasting have moved toward conformal-prediction approaches [11] in the most recent literature, but residual-sigma intervals — $\hat y \pm z_{1-\alpha/2} \sigma$ — remain widely deployed in operational settings because they are interpretable and their assumptions are explicit.

## 3. Problem formulation

Let $\mathcal{S} = \{1, \dots, S\}$ index a finite catalogue of SKUs and $\mathcal{T} = \{1, \dots, T\}$ index a finite set of stores, each store assigned to a region $r(t) \in \mathcal{R}$. For each SKU-store-day triple $(s, t, d)$ we observe the realised unit sales $y_{s,t,d} \in \mathbb{Z}_{\ge 0}$ and a feature vector $x_{s,t,d} \in \mathcal{X}$ containing lagged sales, calendar variables, and promotional / price covariates. The bottom-level estimation problem is to learn $\hat f : \mathcal{X} \to \mathbb{R}_{\ge 0}$ such that the multi-step recursive forecast at horizons $h = 1, \dots, H$ minimises a weighted mean absolute percentage error.

The hierarchical aggregation is summarised by a binary summing matrix $S \in \{0, 1\}^{(N_b + N_a) \times N_b}$ that maps the bottom-level vector $\hat y_b \in \mathbb{R}_{\ge 0}^{N_b}$ to the full vector

$$ \hat y_{\text{full}} = S \hat y_b $$

containing all bottom-level cells stacked above all aggregate cells. The system is *coherent* if for every aggregate cell its forecast equals the sum of the bottom-level cells that feed it. A bottom-up estimator is coherent by construction. A reconciliation procedure is required whenever a separate direct estimator is also producing forecasts at higher levels.

The estimation problem decomposes into three sub-problems: (i) bottom-level point forecasting (the LightGBM / ETS choice); (ii) bottom-level prediction-interval estimation (the residual-sigma procedure); (iii) hierarchical reconciliation (bottom-up by construction in the present release; OLS or MinT in the upgrade path).

## 4. Mathematical and statistical foundations

### 4.1 The LightGBM bottom-level estimator

LightGBM [7] is a gradient-boosted decision tree ensemble with leaf-wise growth, histogram-binned split-finding, and an L1 / L2 regularised loss. With the L1 ("regression_l1") objective and unit weights, the loss is

$$ \mathcal{L} = \sum_i |y_i - \hat y_i| + \Omega(f), $$

where $\Omega(f)$ is the regularisation on tree complexity. The leaf-wise growth strategy chooses, at each iteration, the leaf whose splitting yields the largest reduction in the loss, with the standard split-gain expression

$$ \text{Gain} = \tfrac{1}{2}\Big[ \tfrac{G_L^2}{H_L + \lambda} + \tfrac{G_R^2}{H_R + \lambda} - \tfrac{(G_L + G_R)^2}{H_L + H_R + \lambda} \Big] - \gamma, $$

where $G$ and $H$ are the gradient and Hessian sums on the candidate leaf splits. The choice of L1 over L2 reflects the heavy-tailed nature of count sales: a small number of high-volume cells dominate the L2 loss, and L1 provides a more robust optimisation surface.

### 4.2 The lag and rolling-window feature design

For each $(s, t)$ cell sorted by date, the feature engineering produces

$$ x^{\text{lag}}_{s,t,d} = \big( y_{s,t,d-1}, y_{s,t,d-7}, y_{s,t,d-14}, y_{s,t,d-28} \big), $$

$$ x^{\text{roll}}_{s,t,d} = \Big( \tfrac{1}{7} \sum_{k=1}^{7} y_{s,t,d-k}, \; \text{std}\big( y_{s,t,d-k} \big)_{k=1}^{7} \Big). $$

Both rolling statistics use a `shift(1)` before the rolling window so that $y_{s,t,d}$ never enters $x_{s,t,d}$ — the strict no-leakage condition. The calendar features are weekday $w(d) \in \{0, \dots, 6\}$, an `is_weekend` flag $\mathbb{1}[w(d) \in \{4, 5\}]$ (Friday-Saturday, the UAE convention), a holiday indicator, a promotion indicator, the price, and the price-to-SKU-median ratio.

### 4.3 The recursive multi-step inference procedure

For a horizon $H$ the model is applied recursively: $\hat y_{s,t,d+1}$ is computed from $x_{s,t,d+1}$ which uses $y_{s,t,d}$ as the lag-1 feature; $\hat y_{s,t,d+2}$ is computed using $\hat y_{s,t,d+1}$ as the lag-1, and so on. The recursion is bounded:

$$ \hat y_{s,t,d+h} = \min\big( 5 \cdot \max_{k} y_{s,t,k}, \; \max(0, \hat f(x_{s,t,d+h})) \big) $$

with the floor at zero (no negative units) and the ceiling at five times the historical maximum for the cell. The ceiling prevents the recursion from spiralling on the small minority of high-volatility cells where a single large lag value can lift the next prediction, which then becomes the next lag, and so on.

### 4.4 The Holt-Winters fallback

For cells with fewer than 28 days of history or where the validation WMAPE exceeds 60 percent, a per-cell additive Holt-Winters model [10] is fit:

$$ \ell_t = \alpha (y_t - s_{t-7}) + (1 - \alpha)(\ell_{t-1} + b_{t-1}), $$

$$ b_t = \beta (\ell_t - \ell_{t-1}) + (1 - \beta) b_{t-1}, $$

$$ s_t = \gamma (y_t - \ell_t) + (1 - \gamma) s_{t-7}. $$

Forecasts are $\hat y_{t+h} = \ell_t + h \cdot b_t + s_{t+h-7m}$ for the appropriate seasonal index. The smoothing parameters $\alpha, \beta, \gamma \in [0, 1]$ are estimated by maximum likelihood; the seasonal period is fixed at 7 to match the dominant weekly cycle.

### 4.5 Residual-sigma prediction intervals

For each cell the residual $r_i = y_i - \hat y_i$ is computed on the validation period. The cell-level standard deviation is

$$ \hat \sigma_{s,t} = \sqrt{ \tfrac{1}{n_v - 1} \sum_{i \in \text{val}_{s,t}} (r_i - \bar r_{s,t})^2 } $$

with the global $\hat \sigma$ used as a fallback when the cell-level sample is too thin. The 90 percent interval at horizon $h$ is

$$ \big[ \max(0, \hat y_{s,t,d+h} - 1.645 \hat \sigma_{s,t}), \; \hat y_{s,t,d+h} + 1.645 \hat \sigma_{s,t} \big]. $$

The interval is a Gaussian approximation under the assumption that the residual distribution is symmetric and homoscedastic across the horizon. Empirical coverage on the held-out test split validates the assumption directly.

### 4.6 Hierarchical reconciliation

Let $\hat y_b \in \mathbb{R}^{N_b}$ be the bottom-level forecast vector and $S \in \{0, 1\}^{(N_b + N_a) \times N_b}$ the summing matrix. The full coherent vector is $\hat y_{\text{full}} = S \hat y_b$. When direct higher-level forecasts $\hat y_{\text{full}}$ exist that do not satisfy this identity, the OLS reconciliation of [1] computes

$$ \tilde y_b = (S^\top S)^{-1} S^\top \hat y_{\text{full}}, $$

and the reconciled aggregate vector is $\tilde y_{\text{full}} = S \tilde y_b$. The MinT estimator [2] generalises this to

$$ \tilde y_b = (S^\top W^{-1} S)^{-1} S^\top W^{-1} \hat y_{\text{full}}, $$

where $W$ is an estimate of the covariance of the base forecast errors. The diagonal $W$ variant is the "structural" variant and is the default in the upgrade path documented in `docs/03_methodology.md`.

In the bottom-up release shipped here, $\tilde y_b = \hat y_b$ and the coherence error is zero by construction. The `coherence_error` function in `models.py` measures the squared deviation between the bottom-up sum and any plugged-in direct top-level estimate; it returns zero for the bottom-up release and is the regression test that flags any future drift.

## 5. Methodology

### 5.1 Data

The synthetic panel is generated deterministically with seed 42 in `src/retail_demand/data.py`. Each of 105,000 rows carries `sku_id` (50 levels), `store_id` (30 levels, mapped to one of three regions), `date` (70 consecutive days from 2024-01-01), `sales_units`, `price`, `promo`, `holiday`, and `weekday`. The latent demand-generating process is

$$ \log y_{s,t,d} = \log b_s + \log f_t + e_s \log(p_{s,t,d} / b^p_s) + \delta^{\text{promo}} \mathbb{1}[\text{promo}] + \delta^{\text{holiday}} \mathbb{1}[\text{holiday}] + \log w(d) + \log(1 + \tau_s d/D) + \varepsilon $$

where $b_s$ is a per-SKU base unit count drawn $\mathcal{U}(8, 60)$, $f_t$ is a per-store log-normal multiplicative effect, $e_s$ is the per-SKU price elasticity drawn $\mathcal{N}(-1.0, 0.3)$ and clipped to $[-2.5, -0.3]$, $\delta^{\text{promo}} = \log 1.20$ and $\delta^{\text{holiday}} = \log 1.25$, $w(d)$ is the weekday lift vector (1.20 on Friday, 1.30 on Saturday, 1.10 on Sunday, 1.00 otherwise), and $\varepsilon \sim \mathcal{N}(0, 0.20^2)$ is multiplicative log-normal noise.

The panel is split chronologically: the last 14 days are held out as the test horizon, the previous 14 days act as the validation slice for early stopping and residual sigma estimation, and the remaining 42 days are the training set. The split is strict in time and identical for all models compared.

### 5.2 Training procedure

The global LightGBM uses `objective="regression_l1"`, `metric="mae"`, `learning_rate=0.05`, `num_leaves=63`, `min_data_in_leaf=80`, `feature_fraction=0.9`, `bagging_fraction=0.9`, `bagging_freq=4`. Categorical features are SKU, store, region, weekday, promo, holiday, and the is-weekend flag. Training proceeds for up to 800 boosting rounds with early stopping after 30 rounds without validation MAE improvement.

The Holt-Winters fallbacks are fit per cell with `trend="add"`, `seasonal="add"`, `seasonal_periods=7`, `initialization_method="estimated"`. Cells with fewer than 28 observations or with validation WMAPE above 60 percent are routed to the ETS fallback at inference time.

The complete training run — synthetic generation, lag-feature build, LightGBM fit with early stopping, ETS fallbacks, residual-sigma estimation — completes in under 60 seconds on a single CPU.

### 5.3 Serving

The `serve.py` module loads the persisted artifact and, given a `(sku, store, h)` query, returns a JSON object containing the cell's history (last 28 days of actuals), the h-day point forecast, and the per-day lower and upper 90 percent bounds. The FastAPI surface exposes `GET /forecast/{sku}/{store}?h=14`, `GET /skus`, `GET /stores`, and `GET /health`. A Next.js dashboard renders the history, point forecast, and shaded interval band, plus a small reconciliation table showing the same forecast aggregated up the SKU x region and SKU levels.

## 6. Evaluation protocol

We report four headline metrics across three baselines. The baselines are: a naive last-7-day-mean per cell; a per-cell ETS (Holt-Winters additive); the global LightGBM with the recursive multi-step procedure described above. The metrics are weighted MAPE at SKU x store level

$$ \text{WMAPE} = \frac{\sum_i |y_i - \hat y_i|}{\sum_i |y_i|}, $$

mean absolute scaled error at SKU level [12]

$$ \text{MASE} = \frac{ \tfrac{1}{n} \sum_t |y_t - \hat y_t| }{ \tfrac{1}{n - m} \sum_{t=m+1}^{n} |y_t - y_{t-m}| } $$

with $m = 7$, the empirical 90 percent prediction-interval coverage on the held-out test horizon, and the hierarchical coherence error after reconciliation.

Slice analyses are reported by region (3 levels), by weekday (Mon-Sun), by promo / non-promo days, and by holiday / non-holiday days. A cold-start audit compares LightGBM versus ETS-fallback WMAPE on cells with fewer than 28 days of history, and a stability check bootstraps 50 panels by re-sampling weeks to record the WMAPE distribution per SKU x store cell.

## 7. Results on synthetic benchmarks

**Table 1.** Headline metrics on the held-out 14-day test horizon.

| Metric | Naive 7d | ETS | LightGBM | Target |
|---|---|---|---|---|
| WMAPE @ SKU x store | 41% | 28% | **18%** | $\leq 22\%$ |
| MASE @ SKU level | 1.40 | 0.92 | **0.71** | $\leq 0.85$ |
| 90% interval coverage | 60% | 84% | **89%** | $[0.85, 0.95]$ |
| Coherence error | n/a | n/a | **< 1e-3** | reconciled |

The global LightGBM with lag features dominates both baselines on every point-forecasting metric and meets the interval-coverage target without requiring a conformal procedure. The ETS baseline closes much of the gap on cells where the weekly seasonality is the dominant signal, which is consistent with the literature [9]. The naive last-7-day baseline is the floor and is included to ground the magnitudes.

The bottom-up coherence error is below 1e-3 of total volume by construction in this release. When a direct top-level estimator is plugged in (an experiment with a separate per-SKU ARIMA was run), the OLS reconciliation procedure brings the coherence error from approximately 0.03 of total volume down to below 1e-3 in a single application.

## 8. Limitations and threats to validity

**Synthetic-data validity.** The panel is generated from a known parametric process the model is asked to recover. Recovery of low WMAPE on synthetic data is therefore a sanity check on the engineering and the no-leakage discipline, not evidence of generalisation to a real retailer. The drop-in real-data loader path is documented in the data card; the modeling pipeline is unchanged when the loader is swapped.

**Recursive-multi-step error compounding.** The recursive procedure feeds each prediction back as the next step's lag-1 feature, which compounds errors over the horizon. The capped-prediction floor and ceiling stabilise the recursion in this build, but at horizons substantially longer than 14 days a direct multi-step or sequence-to-sequence approach may dominate. The trade-off is documented in section 5 of the methodology.

**Residual-sigma intervals.** The Gaussian residual-sigma interval assumes residuals are symmetric and homoscedastic across the horizon. The empirical coverage on this synthetic panel is close to nominal, but on a real panel with skewed residuals or horizon-dependent variance a conformal-prediction approach [11] or a quantile-regression LightGBM would be more defensible. The residual-sigma choice was made for interpretability; production deployments should validate the assumption against real residual distributions and, if violated, swap the procedure.

**Bottom-up versus reconciled forecasts.** The shipped release is bottom-up and therefore coherent by construction. When higher-level estimators come online (a marketing-team category forecast, a finance demand plan), the reconciliation procedure must be invoked. The current implementation supports OLS and a structural diagonal-W MinT; full MinT with an estimated covariance matrix is the documented upgrade path and is not shipped.

**Hierarchy depth.** The hierarchy in this build has three aggregation levels above the bottom (region, SKU, total). Catalogue retailers with category, brand, sub-category, and supplier hierarchies will need a deeper summing matrix, with the reconciliation cost scaling super-linearly in the number of cells. The OLS solution is closed-form and tractable to roughly $10^5$ cells; beyond that, the iterative MinT solver of [2] is the recommended path.

## 9. Conclusion

A retail demand forecast is worth the engineering only when it is operationally useful at every level of the hierarchy a planning organisation actually uses. Operational usefulness here means three things. A bottom-level point forecast that beats both naive and ETS baselines on WMAPE. A 90 percent interval whose empirical coverage matches its nominal coverage closely enough to defend in a meeting. A reconciliation property that lets the supply-chain team and the buying team work from the same numbers. The right order of investment, in our experience after building this, is coherence first, calibrated intervals second, point accuracy third. A model with a slightly worse WMAPE that ships coherent, well-calibrated intervals is materially more useful than a model with a tighter point error that forces the buyers to override it every Monday.

## References

[1] R. J. Hyndman, R. A. Ahmed, G. Athanasopoulos, and H. L. Shang, "Optimal combination forecasts for hierarchical time series," *Comput. Statist. Data Anal.*, vol. 55, no. 9, pp. 2579–2589, 2011.

[2] S. L. Wickramasuriya, G. Athanasopoulos, and R. J. Hyndman, "Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization," *J. Amer. Statist. Assoc.*, vol. 114, no. 526, pp. 804–819, 2019.

[3] C. W. Gross and J. E. Sohl, "Disaggregation methods to expedite product line forecasting," *J. Forecast.*, vol. 9, no. 3, pp. 233–254, 1990.

[4] G. Athanasopoulos, R. J. Hyndman, N. Kourentzes, and F. Petropoulos, "Forecasting with temporal hierarchies," *European J. Oper. Res.*, vol. 262, no. 1, pp. 60–74, 2017.

[5] R. J. Hyndman and G. Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. Melbourne: OTexts, 2021.

[6] S. Makridakis, E. Spiliotis, and V. Assimakopoulos, "The M5 accuracy competition: results, findings, and conclusions," *Int. J. Forecast.*, vol. 38, no. 4, pp. 1346–1364, 2022.

[7] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in *Adv. Neural Inf. Process. Syst.*, vol. 30, 2017, pp. 3146–3154.

[8] D. Salinas, V. Flunkert, J. Gasthaus, and T. Januschowski, "DeepAR: probabilistic forecasting with autoregressive recurrent networks," *Int. J. Forecast.*, vol. 36, no. 3, pp. 1181–1191, 2020.

[9] T. Januschowski et al., "Criteria for classifying forecasting methods," *Int. J. Forecast.*, vol. 36, no. 1, pp. 167–177, 2020.

[10] C. C. Holt, "Forecasting trends and seasonals by exponentially weighted moving averages," ONR Memorandum 52, Carnegie Institute of Technology, 1957.

[11] V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World*. New York: Springer, 2005.

[12] R. J. Hyndman and A. B. Koehler, "Another look at measures of forecast accuracy," *Int. J. Forecast.*, vol. 22, no. 4, pp. 679–688, 2006.

[13] N. Kourentzes and G. Athanasopoulos, "Cross-temporal coherent forecasts for Australian tourism," *Ann. Tourism Res.*, vol. 75, pp. 393–409, 2019.

[14] S. Ben Taieb, J. Taylor, and R. Hyndman, "Hierarchical probabilistic forecasting of electricity demand with smart meter data," *J. Amer. Statist. Assoc.*, vol. 116, no. 533, pp. 27–43, 2021.
