"""LightGBM bottom-up forecaster + ETS fallback + simple reconciliation."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import FEAT_COLS, build_design, encode_ids

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class DemandArtifact:
    booster: lgb.Booster
    sigma: float                                # global residual std for intervals
    cell_sigma: dict[tuple[str, str], float] = field(default_factory=dict)


def _wmape(y, yhat):
    y = np.asarray(y, dtype=float); yhat = np.asarray(yhat, dtype=float)
    s = np.abs(y).sum()
    return float(np.abs(y - yhat).sum() / s) if s > 0 else float("nan")


def fit_lgbm(train: pd.DataFrame, val: pd.DataFrame) -> tuple[lgb.Booster, float, dict]:
    train_d = encode_ids(build_design(train))
    val_d = encode_ids(build_design(val))
    train_d = train_d.dropna(subset=[f"lag_{l}" for l in (1, 7, 14, 28)])
    val_d = val_d.dropna(subset=[f"lag_{l}" for l in (1, 7, 14, 28)])

    Xt = train_d[FEAT_COLS]; yt = train_d["sales_units"].values
    Xv = val_d[FEAT_COLS]; yv = val_d["sales_units"].values

    cat = ["sku_code", "store_code", "region_code", "weekday", "promo", "holiday", "is_weekend"]
    dt = lgb.Dataset(Xt, label=yt, categorical_feature=cat)
    dv = lgb.Dataset(Xv, label=yv, reference=dt, categorical_feature=cat)
    params = dict(
        objective="regression_l1",
        metric="mae",
        learning_rate=0.05,
        num_leaves=63,
        min_data_in_leaf=80,
        feature_fraction=0.9,
        bagging_fraction=0.9,
        bagging_freq=4,
        verbose=-1,
    )
    booster = lgb.train(
        params, dt, num_boost_round=800,
        valid_sets=[dv], callbacks=[lgb.early_stopping(30, verbose=False)],
    )

    yhat = booster.predict(Xv)
    sigma = float(np.std(yv - yhat))
    cell_sigma: dict[tuple[str, str], float] = {}
    for (sku, store), grp in val_d.groupby(["sku_id", "store_id"], observed=True):
        Xs = grp[FEAT_COLS]; ys = grp["sales_units"].values
        ys_hat = booster.predict(Xs)
        cell_sigma[(sku, store)] = float(np.std(ys - ys_hat))

    metrics = {
        "wmape_val": _wmape(yv, yhat),
        "mae_val": float(np.mean(np.abs(yv - yhat))),
        "n_train": int(len(yt)),
        "n_val": int(len(yv)),
    }
    return booster, sigma, cell_sigma, metrics


def fit_ets_fallback(train: pd.DataFrame) -> dict[tuple[str, str], object]:
    """One ETS per (SKU, store). Used as a fallback for high-WMAPE LGBM cells."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    out: dict[tuple[str, str], object] = {}
    for (sku, store), grp in train.groupby(["sku_id", "store_id"], observed=True):
        s = grp.sort_values("date")["sales_units"].astype(float).values
        if len(s) < 28:
            continue
        try:
            m = ExponentialSmoothing(s, trend="add", seasonal="add", seasonal_periods=7,
                                     initialization_method="estimated").fit(disp=False)
            out[(sku, store)] = m
        except Exception:
            continue
    return out


def recursive_forecast(
    booster: lgb.Booster,
    history: pd.DataFrame,
    h: int,
    sigma: float,
    cell_sigma: dict[tuple[str, str], float] | None = None,
) -> pd.DataFrame:
    """Forecast h days ahead per (sku, store) by recursive single-step prediction."""
    history = history.sort_values(["sku_id", "store_id", "date"]).copy()
    last_date = history["date"].max()

    out_rows = []
    for (sku, store), grp in history.groupby(["sku_id", "store_id"], observed=True):
        h_grp = grp.copy()
        sigma_cell = (cell_sigma or {}).get((sku, store), sigma)
        for step in range(1, h + 1):
            next_date = pd.Timestamp(last_date) + pd.Timedelta(days=step)
            row = {
                "sku_id": sku,
                "store_id": store,
                "region": grp["region"].iloc[-1],
                "date": next_date.date(),
                "sales_units": np.nan,
                "price": float(grp["price"].iloc[-1]),
                "promo": int(grp["promo"].iloc[-7:].mode().iloc[0]) if len(grp) >= 7 else 0,
                "holiday": 0,
                "weekday": int(next_date.weekday()),
            }
            extended = pd.concat([h_grp, pd.DataFrame([row])], ignore_index=True)
            d = encode_ids(build_design(extended))
            last = d.iloc[[-1]]
            yhat = float(booster.predict(last[FEAT_COLS])[0])
            yhat = max(0.0, yhat)
            extended.loc[extended.index[-1], "sales_units"] = yhat
            h_grp = extended
            out_rows.append({
                "sku_id": sku, "store_id": store, "region": row["region"],
                "date": row["date"],
                "forecast": float(yhat),
                "lower": float(max(0.0, yhat - 1.645 * sigma_cell)),
                "upper": float(yhat + 1.645 * sigma_cell),
            })
    return pd.DataFrame(out_rows)


def reconcile_bottom_up(forecasts: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Aggregate the bottom forecast up the hierarchy. Bottom-up is coherent by construction."""
    out: dict[str, pd.DataFrame] = {}
    out["sku_store"] = forecasts.copy()
    out["sku_region"] = (
        forecasts.groupby(["sku_id", "region", "date"], observed=True)
                 .agg(forecast=("forecast", "sum"), lower=("lower", "sum"), upper=("upper", "sum"))
                 .reset_index()
    )
    out["sku"] = (
        forecasts.groupby(["sku_id", "date"], observed=True)
                 .agg(forecast=("forecast", "sum"), lower=("lower", "sum"), upper=("upper", "sum"))
                 .reset_index()
    )
    out["total"] = (
        forecasts.groupby(["date"], observed=True)
                 .agg(forecast=("forecast", "sum"), lower=("lower", "sum"), upper=("upper", "sum"))
                 .reset_index()
    )
    return out


def coherence_error(reconciled: dict[str, pd.DataFrame]) -> float:
    """Sum of squared deviation between bottom-up sums and any direct top-level estimates.

    With a pure bottom-up estimator this is zero by construction; we keep the function
    so callers can swap in MinT or top-down later and verify coherence.
    """
    bottom = reconciled["sku_store"]
    sku_total = bottom.groupby(["sku_id", "date"], observed=True)["forecast"].sum().reset_index()
    direct = reconciled["sku"]
    merged = sku_total.merge(direct, on=["sku_id", "date"], suffixes=("_bu", "_top"))
    return float(((merged["forecast_bu"] - merged["forecast_top"]) ** 2).sum())


def save_artifact(art: DemandArtifact, name: str = "demand_artifact.pkl") -> Path:
    path = MODEL_DIR / name
    joblib.dump(art, path)
    return path


def load_artifact(name: str = "demand_artifact.pkl") -> DemandArtifact:
    return joblib.load(MODEL_DIR / name)
