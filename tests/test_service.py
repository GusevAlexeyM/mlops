import os
import sqlite3
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

# Добавляем корень проекта и service в PYTHONPATH
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SERVICE_DIR = os.path.join(ROOT_DIR, "service")
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, SERVICE_DIR)

import app as flask_app
import predict as prediction_models


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Тестовый клиент Flask с изолированной SQLite-базой и тестовой моделью."""
    test_db = str(tmp_path / "test_predictions.db")
    monkeypatch.setattr(flask_app, "DB_PATH", test_db)
    monkeypatch.setitem(flask_app.tokens, "test-ci-token", "ci_user")
    flask_app.init_db()

    # Подменяем предиктор на мини-модель Ridge, обученную на 7 фичах
    X_dummy = pd.DataFrame(
        [
            [35.0, 9, 1, 0, 0, True, False],
            [54.0, 12, 0, 1, 0, False, False],
            [78.0, 17, 0, 0, 1, False, True],
            [42.0, 5, 1, 0, 0, False, True],
        ],
        columns=prediction_models.FEATURES,
    )
    y_dummy = np.array([9_500_000, 14_200_000, 21_000_000, 11_000_000])

    reg = Ridge(alpha=1.0).fit(X_dummy, y_dummy)

    def test_predictor(X):
        df = pd.DataFrame(X, columns=prediction_models.FEATURES)
        return reg.predict(df)

    monkeypatch.setitem(flask_app.app.config, "predictor", test_predictor)
    monkeypatch.setitem(flask_app.app.config, "model_name", "ci_ridge_model")
    monkeypatch.setitem(flask_app.app.config, "TESTING", True)

    with flask_app.app.test_client() as test_client:
        yield test_client


def test_baseline_predictor_contract():
    """Проверка контракта базового предиктора: принимает матрицу X, возвращает список цен."""
    predictor = prediction_models.get_predictor("baseline_const")
    sample_X = [
        [50.1, 9, 0, 0, 1, False, False],
        [88.0, 21, 0, 0, 1, False, True],
    ]
    preds = predictor(sample_X)
    assert len(preds) == 2
    assert all(p > 0 and np.isfinite(p) for p in preds)


def test_api_predict_and_sqlite_logging(client):
    """Проверка POST /api/numbers, авторизации, записи в SQLite и /dashboard."""
    payload = {"area": 56.0, "total_floors": 9, "rooms": 2, "floor": 5}

    # 1. Без токена должен вернуться 401
    resp_unauth = client.post("/api/numbers", json=payload)
    assert resp_unauth.status_code == 401

    # 2. С валидным токеном возвращается адекватная цена
    resp = client.post(
        "/api/numbers",
        json=payload,
        headers={"Authorization": "Bearer test-ci-token"},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"
    assert isinstance(body["data"], int)
    assert 1_000_000 < body["data"] < 100_000_000

    # 3. Запись появилась в SQLite и отображается на /dashboard
    records, stats = flask_app.get_dashboard_data(limit=10)
    assert stats["total"] == 1
    assert stats["ok_count"] == 1
    first_record = next(iter(records))
    assert first_record["raw_input"]["area"] == 56.0

    dash_resp = client.get("/dashboard")
    assert dash_resp.status_code == 200
    assert "ci_ridge_model" in dash_resp.get_data(as_text=True)


def test_monitoring_uses_http_status_and_active_model_version(client, monkeypatch):
    payload = {"area": 56.0, "total_floors": 9, "rooms": 2, "floor": 5}
    headers = {"Authorization": "Bearer test-ci-token"}
    ticks = iter([0.0, 0.01, 1.0, 1.03, 2.0, 2.05])
    monkeypatch.setattr(flask_app, "perf_counter", lambda: next(ticks))
    predictor = flask_app.app.config["predictor"]
    predictor.model_version = "LinReg v1"
    predictor.monitoring_reference = {"count": 2, "area": [2, 0, 0, 0], "rooms": [0, 2, 0, 0]}

    assert client.post("/api/numbers", json=payload, headers=headers).status_code == 200
    assert client.post("/api/numbers", data="invalid", headers=headers).status_code == 415

    def broken_predictor(_rows):
        raise RuntimeError("prediction failed")

    broken_predictor.model_version = predictor.model_version
    broken_predictor.monitoring_reference = predictor.monitoring_reference
    monkeypatch.setitem(flask_app.app.config, "predictor", broken_predictor)
    monkeypatch.setitem(flask_app.app.config, "PROPAGATE_EXCEPTIONS", False)
    assert client.post("/api/numbers", json=payload, headers=headers).status_code == 500

    records, stats = flask_app.get_dashboard_data()
    assert [record["http_status"] for record in records] == [500, 415, 200]
    assert stats["p95"] == pytest.approx(50)
    assert stats["http_5xx_pct"] == pytest.approx(100 / 3)
    dashboard = client.get("/dashboard").get_data(as_text=True)
    assert "50.0 мс" in dashboard and "33.3%" in dashboard and "100.0 п.п." in dashboard
    assert "Объявлений в обучающей выборке — 2. Успешных запросов к этой версии — 1." in dashboard


def test_monitoring_migrates_existing_log_database(tmp_path, monkeypatch):
    db_path = str(tmp_path / "legacy.db")
    monkeypatch.setattr(flask_app, "DB_PATH", db_path)
    with sqlite3.connect(db_path) as conn:
        conn.executescript("""
            CREATE TABLE prediction_logs (
                id INTEGER PRIMARY KEY, timestamp TEXT, model TEXT, status TEXT,
                raw_input TEXT, features TEXT, prediction INTEGER, error TEXT
            );
            INSERT INTO prediction_logs
            VALUES (1, '2026-01-01', 'baseline', 'success', '{}', NULL, 10000000, NULL);
        """)

    flask_app.init_db()
    flask_app.init_db()
    records, stats = flask_app.get_dashboard_data()
    assert stats["total"] == 1 and stats["ok_count"] == 1
    assert stats["measured"] == 0 and stats["p95"] is None and stats["http_5xx_pct"] is None
    assert records[0]["prediction"] == 10_000_000 and records[0]["model_version"] is None


def test_chat_auth_history_and_validation(client, monkeypatch):
    expected = [
        {"role": "user", "content": "Что такое этажность?"},
        {"role": "assistant", "content": "Количество этажей в доме."},
        {"role": "user", "content": "А этаж квартиры?"},
    ]
    headers = {"Authorization": "Bearer test-ci-token"}
    assert client.post("/api/chat", json={"messages": expected}).status_code == 401
    assert client.post("/api/chat", json={"messages": expected[:2]}, headers=headers).status_code == 400
    assert client.post("/api/chat", json={"messages": [{"role": "system", "content": "x"}]},
                       headers=headers).status_code == 400

    def fake_run(messages):
        assert [msg.text for msg in messages[1:]] == [item["content"] for item in expected]
        return {"replies": [flask_app.chat.ChatMessage.from_assistant("Этаж квартиры.")]}

    monkeypatch.setattr(flask_app.chat, "OllamaChatGenerator", lambda **kwargs: SimpleNamespace(run=fake_run))
    response = client.post("/api/chat", json={"messages": expected}, headers=headers)
    assert response.status_code == 200
    assert response.json["reply"] == "Этаж квартиры."
    assert flask_app.get_dashboard_data()[1]["total"] == 0


def test_chat_unavailable(client, monkeypatch):
    def offline(*args, **kwargs):
        raise ConnectionError("Ollama offline")

    monkeypatch.setattr(flask_app.chat, "answer", offline)
    response = client.post(
        "/api/chat", json={"messages": [{"role": "user", "content": "Привет"}]},
        headers={"Authorization": "Bearer test-ci-token"},
    )
    assert response.status_code == 503
    assert "Чат временно недоступен" in response.json["error"]
