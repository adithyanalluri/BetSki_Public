from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import main as api_main


client = TestClient(api_main.app)


def test_model_evaluation_returns_saved_payload(monkeypatch) -> None:
    monkeypatch.setattr(
        api_main,
        "load_saved_evaluation",
        lambda: {"status": "success", "core_metrics": {"model_accuracy": 0.6}},
    )

    response = client.get("/model/evaluation")

    assert response.status_code == 200
    assert response.json()["served_from"] == "saved_json"
    assert response.json()["core_metrics"]["model_accuracy"] == 0.6


def test_model_evaluation_computes_when_saved_payload_missing(monkeypatch) -> None:
    monkeypatch.setattr(api_main, "load_saved_evaluation", lambda: None)
    monkeypatch.setattr(
        api_main,
        "evaluate_from_store",
        lambda: {"status": "success", "total_completed_predictions": 2},
    )

    response = client.get("/model/evaluation")

    assert response.status_code == 200
    assert response.json()["served_from"] == "computed"
    assert response.json()["total_completed_predictions"] == 2


def test_model_backtest_returns_saved_payload(monkeypatch) -> None:
    monkeypatch.setattr(
        api_main,
        "load_saved_backtest",
        lambda: {"status": "success", "strategies": []},
    )

    response = client.get("/model/backtest")

    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "strategies": [],
        "served_from": "saved_json",
    }


def test_model_backtest_computes_when_saved_payload_missing(monkeypatch) -> None:
    monkeypatch.setattr(api_main, "load_saved_backtest", lambda: None)
    monkeypatch.setattr(
        api_main,
        "backtest_from_store",
        lambda: {"status": "success", "strategies": [{"strategy": "flat"}]},
    )

    response = client.get("/model/backtest")

    assert response.status_code == 200
    assert response.json()["served_from"] == "computed"
    assert response.json()["strategies"] == [{"strategy": "flat"}]

