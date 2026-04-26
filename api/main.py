"""FastAPI service for SKU x store demand forecasts."""
from __future__ import annotations

from datetime import date, timedelta

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Retail Demand Forecasting", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class HistoryPoint(BaseModel):
    date: str
    actual: int


class ForecastPoint(BaseModel):
    date: str
    forecast: float
    lower: float
    upper: float


class ForecastResponse(BaseModel):
    sku: str
    store: str
    history: list[HistoryPoint]
    forecast: list[ForecastPoint]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/skus", response_model=list[str])
def list_skus() -> list[str]:
    try:
        from retail_demand.serve import _load_panel
        return sorted(_load_panel()["sku_id"].unique().tolist())
    except FileNotFoundError:
        return [f"S-{i+1:03d}" for i in range(50)]


@app.get("/stores", response_model=list[str])
def list_stores() -> list[str]:
    try:
        from retail_demand.serve import _load_panel
        return sorted(_load_panel()["store_id"].unique().tolist())
    except FileNotFoundError:
        return [f"T-{i+1:02d}" for i in range(30)]


@app.get("/forecast/{sku}/{store}", response_model=ForecastResponse)
def get_forecast(sku: str, store: str, h: int = 14) -> ForecastResponse:
    try:
        from retail_demand.serve import forecast as _forecast
        out = _forecast(sku, store, h=h)
        return ForecastResponse(**out)
    except FileNotFoundError:
        # placeholder so the UI still renders before training
        today = date.today()
        history = [
            {"date": (today - timedelta(days=27 - i)).isoformat(), "actual": 20 + (i % 7) * 3}
            for i in range(28)
        ]
        forecast = []
        for i in range(1, h + 1):
            base = 22.0 + 4.0 * ((i + 4) % 7) / 6.0
            forecast.append({
                "date": (today + timedelta(days=i)).isoformat(),
                "forecast": float(base),
                "lower": float(max(0, base - 6)),
                "upper": float(base + 6),
            })
        return ForecastResponse(sku=sku, store=store, history=history, forecast=forecast)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
