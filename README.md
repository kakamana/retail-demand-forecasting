# Retail Demand Forecasting (SKU-Store)

> **Hierarchical SKU-store-day forecasting with reconciliation across aggregation levels.** LightGBM with lag features (lag1/7/14/28), an ETS fallback via statsmodels, and a custom bottom-up / top-down reconciliation across SKU x store, region, and total. Hits a `GET /forecast/{sku}/{store}` endpoint that returns history + forecast + 90% interval.

![Python](https://img.shields.io/badge/python-3.11-blue) ![LightGBM](https://img.shields.io/badge/LightGBM-4.x-green) ![statsmodels](https://img.shields.io/badge/statsmodels-0.14-blue) ![License](https://img.shields.io/badge/license-MIT-green)

## Why this project
- A retail forecast that is right at SKU x store but inconsistent at category / region level is operationally useless - the supply-chain team plans at one hierarchy, the buying team at another.
- This project ships a forecast that is **coherent at every level**: a LightGBM bottom-up estimator with lag features, an ETS fallback for low-volume SKU x store cells, and a reconciliation step that minimises the squared deviation across the hierarchy.
- Synthetic 105,000-row panel: 50 SKUs x 30 stores x 70 days = 105k rows with weekday, holiday, promo, and price effects.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology - LightGBM lag + ETS + reconciliation](./docs/03_methodology.md)
- [Evaluation - WMAPE, MASE, coherence error](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) - [Sources](./data/data_sources.md)
- [Notebooks](./notebooks/) - [Source](./src/retail_demand/) - [API](./api/main.py) - [UI](./ui/app/page.tsx)

## Headline results (target)

| Metric | Naive last-7d | ETS | LightGBM | Target |
|---|---|---|---|---|
| WMAPE @ SKU x store | 41% | 28% | **18%** | <= 22% |
| MASE @ SKU level | 1.40 | 0.92 | **0.71** | <= 0.85 |
| 90% interval coverage | 60% | 84% | **89%** | >= 85% |
| Hierarchical coherence error | n/a | n/a | **< 1e-3** | reconciled |

## Quickstart

```bash
pip install -e ".[dev]"
python -m retail_demand.data       # generate 105k-row panel
jupyter lab notebooks/
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python - pandas - numpy - scikit-learn - statsmodels (ETS) - LightGBM - matplotlib - seaborn - joblib - FastAPI - Next.js - Tailwind

## Author
Asad - MADS @ University of Michigan - Dubai HR
