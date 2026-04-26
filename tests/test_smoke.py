from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_skus():
    r = client.get("/skus")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_forecast_placeholder():
    r = client.get("/forecast/S-001/T-01?h=7")
    assert r.status_code == 200
    body = r.json()
    assert len(body["forecast"]) == 7
    for p in body["forecast"]:
        assert p["lower"] <= p["forecast"] <= p["upper"]


def test_data_generator_deterministic():
    from retail_demand.data import generate_panel
    a, _ = generate_panel(seed=42)
    b, _ = generate_panel(seed=42)
    assert (a.head(500) == b.head(500)).all().all()


def test_lag_features_no_leakage():
    """Lag-1 of the first row in each (sku, store) cell should be NaN."""
    import pandas as pd
    from retail_demand.data import generate_panel
    from retail_demand.features import add_lag_features

    panel, _ = generate_panel(seed=42)
    panel = panel.head(2000)
    out = add_lag_features(panel)
    first_per_cell = out.groupby(["sku_id", "store_id"], observed=True).head(1)
    assert first_per_cell["lag_1"].isna().all()
