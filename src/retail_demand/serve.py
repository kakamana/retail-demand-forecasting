"""Inference helpers: forecast(sku, store, h) -> history + forecast + interval."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import models

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA_DIR / "processed"


@lru_cache(maxsize=1)
def _load() -> models.DemandArtifact:
    return models.load_artifact()


@lru_cache(maxsize=1)
def _load_panel() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "panel.parquet")


def forecast(sku: str, store: str, h: int = 14) -> dict:
    art = _load()
    panel = _load_panel()
    cell = panel[(panel["sku_id"] == sku) & (panel["store_id"] == store)].sort_values("date")
    if cell.empty:
        raise KeyError(f"no history for ({sku}, {store})")
    fc = models.recursive_forecast(art.booster, cell, h=h, sigma=art.sigma, cell_sigma=art.cell_sigma)
    return dict(
        sku=sku,
        store=store,
        history=[
            {"date": str(r["date"]), "actual": int(r["sales_units"])}
            for r in cell[["date", "sales_units"]].to_dict(orient="records")[-28:]
        ],
        forecast=[
            {
                "date": str(r["date"]),
                "forecast": float(r["forecast"]),
                "lower": float(r["lower"]),
                "upper": float(r["upper"]),
            }
            for r in fc.to_dict(orient="records")
        ],
    )
