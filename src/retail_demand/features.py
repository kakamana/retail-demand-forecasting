"""Lag-and-calendar features for the LightGBM forecaster.

All lag features are computed strictly on past observations - no leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (1, 7, 14, 28)
ROLL_WINDOW = 7


def add_lag_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Add lag_1, lag_7, lag_14, lag_28, rmean_7, rstd_7 per (sku, store).

    Input must be sorted by date within each cell.
    """
    panel = panel.sort_values(["sku_id", "store_id", "date"]).copy()
    g = panel.groupby(["sku_id", "store_id"], sort=False, observed=True)
    for lag in LAGS:
        panel[f"lag_{lag}"] = g["sales_units"].shift(lag)
    # rolling stats use only past observations (shift(1) before rolling)
    shifted = g["sales_units"].shift(1)
    panel["rmean_7"] = shifted.groupby([panel["sku_id"], panel["store_id"]]).rolling(ROLL_WINDOW, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    panel["rstd_7"] = shifted.groupby([panel["sku_id"], panel["store_id"]]).rolling(ROLL_WINDOW, min_periods=1).std().reset_index(level=[0, 1], drop=True)
    panel["rstd_7"] = panel["rstd_7"].fillna(0.0)
    return panel


def add_calendar_features(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    if "weekday" not in out.columns:
        out["weekday"] = pd.to_datetime(out["date"]).dt.weekday
    out["is_weekend"] = out["weekday"].isin([4, 5]).astype(int)   # UAE weekend = Fri/Sat
    out["dom"] = pd.to_datetime(out["date"]).dt.day
    return out


def add_price_features(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    out["log_price"] = np.log(out["price"].clip(lower=0.01))
    median_per_sku = out.groupby("sku_id")["price"].transform("median")
    out["price_ratio"] = out["price"] / median_per_sku.replace(0, np.nan)
    out["price_ratio"] = out["price_ratio"].fillna(1.0)
    return out


def build_design(panel: pd.DataFrame) -> pd.DataFrame:
    out = add_lag_features(panel)
    out = add_calendar_features(out)
    out = add_price_features(out)
    return out


FEAT_COLS = (
    [f"lag_{l}" for l in LAGS] +
    ["rmean_7", "rstd_7",
     "weekday", "is_weekend", "dom",
     "promo", "holiday",
     "log_price", "price_ratio",
     "sku_code", "store_code", "region_code"]
)


def encode_ids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sku_code"] = out["sku_id"].astype("category").cat.codes
    out["store_code"] = out["store_id"].astype("category").cat.codes
    out["region_code"] = out["region"].astype("category").cat.codes
    return out
