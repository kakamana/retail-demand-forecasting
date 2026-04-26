# Business Requirements - Retail Demand Forecasting

## 1. Problem Statement
Retail supply chains plan inventory at SKU x store x day. Buying teams plan at SKU x category x region. Both need to use the same forecast. A forecast that is accurate at the bottom level but inconsistent at higher levels of the hierarchy is operationally useless: somebody (usually the buyer) ends up overriding the bottom-up numbers with their own estimate, and the OOS / overstock cycle persists.

This project produces a SKU x store x day forecast 14 days ahead, plus reconciled aggregates at SKU x region and SKU level, with a 90% prediction interval.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| Replenishment Planner | Right inventory at the right store | WMAPE @ SKU x store <= 22% |
| Category Buyer | Right total quantity ordered | MASE @ SKU level <= 0.85 |
| Supply-Chain Manager | One-number forecast | Coherence error < 1e-3 |
| Store Manager | Stock-out prevention | 90% interval coverage >= 85% |

## 3. Business Objectives
1. Achieve **WMAPE <= 22%** at the SKU x store level on the held-out test.
2. Hit **MASE <= 0.85** at the SKU level.
3. Maintain **90% interval coverage >= 85%**.
4. Produce a **hierarchically coherent** forecast - bottom-up sums match top-level estimates after reconciliation.

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| WMAPE @ SKU x store | weighted MAPE on test horizon | <= 22% | 41% (naive last-7d) |
| MASE @ SKU | mean abs scaled error | <= 0.85 | 1.40 |
| 90% interval coverage | share of actuals within band | >= 85% | 60% |
| Coherence error | sum sq deviation top-down vs bottom-up | < 1e-3 | n/a |

## 5. Scope
**In:** SKU x store x daily forecast for one category over 14-day horizon.
**Out:** Multi-category cross-effects, supplier-lead-time optimisation, store-opening calendar overrides.

## 6. Constraints
- **Latency:** API single-call (one SKU x store) p95 < 200 ms.
- **Compute:** CPU only.
- **Data hygiene:** never use future leakage in lag features.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Cold-start SKUs (< 28 days history) | High | Medium | Fall back to ETS or pooled mean |
| Promo cannibalisation across SKUs | Medium | High | Cross-SKU promo flags as features (future work) |
| Public-holiday calendar drift | Medium | Medium | Holiday flag in features; manual review of new holidays |

## 8. Timeline
- **Week 1** - Synthetic generator + lag features + LightGBM
- **Week 2** - ETS fallback + interval coverage
- **Week 3** - Reconciliation matrix + API
- **Week 4** - UI + documentation; ship
