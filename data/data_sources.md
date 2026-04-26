# Data Sources - Retail Demand Forecasting

## Primary

| # | Source | URL | Use |
|---|---|---|---|
| 1 | Synthetic generator | `src/retail_demand/data.py` | 105k-row SKU x store x day panel |

## Reference / drop-in benchmarks

| Source | URL | Use |
|---|---|---|
| M5 Forecasting (Walmart) | https://www.kaggle.com/c/m5-forecasting-accuracy | Standard hierarchical retail panel |
| Rossmann Store Sales | https://www.kaggle.com/c/rossmann-store-sales | Daily store-level demand |
| Favorita Grocery Sales | https://www.kaggle.com/c/favorita-grocery-sales-forecasting | SKU x store x day with promo |

## Reproducing
```bash
python -m retail_demand.data
```
