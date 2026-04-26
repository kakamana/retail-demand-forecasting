"""Synthetic SKU x store x day panel.

50 SKUs * 30 stores * 70 days = 105,000 rows.

Run as a module:
    python -m retail_demand.data
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA_DIR / "processed"

N_SKUS = 50
N_STORES = 30
N_DAYS = 70
START = date(2024, 1, 1)


def _region_for(store_idx: int) -> str:
    if store_idx < 10:
        return "North"
    if store_idx < 20:
        return "Central"
    return "South"


def generate_panel(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    base_units = rng.uniform(8.0, 60.0, size=N_SKUS)
    base_prices = rng.uniform(5.0, 60.0, size=N_SKUS)
    elast = np.clip(rng.normal(loc=-1.0, scale=0.3, size=N_SKUS), -2.5, -0.3)
    trend_pct = rng.uniform(-0.05, 0.05, size=N_SKUS)
    store_fe = rng.lognormal(mean=0.0, sigma=0.20, size=N_STORES)

    weekday_lift = np.array([1.00, 1.00, 1.00, 1.00, 1.20, 1.30, 1.10])  # Mon..Sun
    holiday_days = {5, 12, 25, 33, 51}                                   # 5 holidays in 70 days

    rows = []
    for i in range(N_SKUS):
        bp = base_prices[i]; b = base_units[i]; e = elast[i]; tr = trend_pct[i]
        sku = f"S-{i+1:03d}"
        for j in range(N_STORES):
            store = f"T-{j+1:02d}"
            region = _region_for(j)
            for d in range(N_DAYS):
                day = START + timedelta(days=d)
                weekday = day.weekday()
                holiday = int(d in holiday_days)
                promo = int(rng.uniform() < 0.15)
                discount = rng.uniform(0.10, 0.25) if promo else 0.0
                price_noise = rng.normal(0.0, 0.02)
                price = max(0.5, bp * (1.0 - discount) * (1.0 + price_noise))
                lin_trend = 1.0 + tr * (d / N_DAYS)

                log_demand = (
                    np.log(b)
                    + np.log(store_fe[j])
                    + e * np.log(price / bp)
                    + (np.log(1.20) if promo else 0.0)
                    + (np.log(1.25) if holiday else 0.0)
                    + np.log(weekday_lift[weekday])
                    + np.log(lin_trend)
                    + rng.normal(0.0, 0.20)
                )
                units = max(0, int(round(np.exp(log_demand))))
                rows.append({
                    "sku_id": sku, "store_id": store, "region": region, "date": day,
                    "sales_units": int(units), "price": round(float(price), 2),
                    "promo": int(promo), "holiday": int(holiday), "weekday": int(weekday),
                })
    panel = pd.DataFrame(rows)
    region_map = panel[["store_id", "region"]].drop_duplicates().reset_index(drop=True)
    return panel, region_map


def split_and_save(panel: pd.DataFrame, region_map: pd.DataFrame, h: int = 14) -> dict[str, Path]:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    paths = {}
    paths["full"] = PROCESSED / "panel.parquet"; panel.to_parquet(paths["full"], index=False)
    paths["region_map"] = PROCESSED / "region_map.parquet"; region_map.to_parquet(paths["region_map"], index=False)

    cutoff = panel["date"].max() - pd.Timedelta(days=h)
    train = panel[panel["date"] <= cutoff].reset_index(drop=True)
    test = panel[panel["date"] > cutoff].reset_index(drop=True)
    paths["train"] = PROCESSED / "panel_train.parquet"; train.to_parquet(paths["train"], index=False)
    paths["test"] = PROCESSED / "panel_test.parquet";   test.to_parquet(paths["test"], index=False)
    return paths


def main() -> None:
    panel, region_map = generate_panel()
    paths = split_and_save(panel, region_map)
    print(f"wrote {len(panel):,} rows -> {paths['full']}")
    print(f"  train: {len(pd.read_parquet(paths['train'])):,} rows -> {paths['train']}")
    print(f"  test:  {len(pd.read_parquet(paths['test'])):,} rows -> {paths['test']}")


if __name__ == "__main__":
    main()
