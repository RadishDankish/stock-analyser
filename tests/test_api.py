from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "full" in body["variants"]


def test_snapshot():
    response = client.get("/api/tickers/NVDA/snapshot?as_of=2024-06-30")
    assert response.status_code == 200
    body = response.json()
    assert body["metrics"]["ticker"] == "NVDA"
    assert body["technical"]["price"] is not None
    assert body["profile"]["name"]


def test_research_endpoint():
    response = client.post(
        "/api/research",
        json={
            "ticker": "MSFT",
            "as_of": "2023-06-30",
            "variant": "full",
            "include_evaluation": False,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ticker"] == "MSFT"
    run_id = body["run_id"]
    detail = client.get(f"/api/runs/{run_id}")
    assert detail.status_code == 200
    assert detail.json()["report"]["run_id"] == run_id
    traces = client.get(f"/api/runs/{run_id}/traces").json()["traces"]
    assert traces
    evidence = client.get(f"/api/runs/{run_id}/evidence").json()
    assert evidence["claims"]


def test_invalid_date():
    response = client.post(
        "/api/research",
        json={"ticker": "AAPL", "as_of": "2999-01-01", "variant": "full"},
    )
    assert response.status_code == 400
