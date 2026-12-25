import argparse
from datetime import datetime
import json
import os
import sqlite3
from logging.config import dictConfig
from time import perf_counter

from flask import Flask, g, render_template, request
from httpx import HTTPError
from ollama import ResponseError

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "encoding": "utf-8",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)

import dotenv
config = {
    **dotenv.dotenv_values('.env.example'),
    **{k: v for k, v in dotenv.dotenv_values('.env').items() if v is not None},
}

from flask_cors import CORS
cors = CORS(app, resources={r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5500")}})

from flask_httpauth import HTTPTokenAuth
auth = HTTPTokenAuth(scheme='Bearer')
tokens = {config['APP_TOKEN']: "user1"}


@auth.verify_token
def verify_token(token):
    if token in tokens:
        return tokens[token]


try:
    from . import chat, monitoring
    from . import predict as prediction_models
except ImportError:
    import chat
    import monitoring
    import predict as prediction_models

MODEL_NAME = config.get("MODEL_NAME", "baseline_const")
DB_PATH = "service/predictions.db"

app.config["model_name"] = MODEL_NAME
app.config["predictor"] = None


# ----------------------------- Работа с SQLite -----------------------------
def get_db_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Создает или обновляет таблицу логов предсказаний."""
    with get_db_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                raw_input TEXT NOT NULL,
                features TEXT,
                prediction INTEGER,
                error TEXT,
                http_status INTEGER,
                duration_ms REAL,
                model_version TEXT
            )
            """
        )
        columns = {column["name"] for column in conn.execute("PRAGMA table_info(prediction_logs)")}
        new_columns = {"http_status": "INTEGER", "duration_ms": "REAL", "model_version": "TEXT"}
        for name, sql_type in new_columns.items():
            if name not in columns:
                conn.execute(f"ALTER TABLE prediction_logs ADD COLUMN {name} {sql_type}")


def log_prediction(
    raw_input: dict,
    features: dict | None,
    output_price: int | None,
    status: str,
    error: str | None = None,
    *,
    http_status: int | None = None,
    duration_ms: float | None = None,
    model_version: str | None = None,
):
    """Записывает вход и выход модели в SQLite."""
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (
                timestamp, model, status, raw_input, features, prediction, error,
                http_status, duration_ms, model_version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                app.config.get("model_name", MODEL_NAME),
                status,
                json.dumps(raw_input, ensure_ascii=False),
                json.dumps(features, ensure_ascii=False) if features else None,
                output_price,
                error,
                http_status,
                duration_ms,
                model_version,
            ),
        )
        conn.commit()


def get_dashboard_data(limit: int = 100) -> tuple[list[dict], dict]:
    """Возвращает последние записи и агрегированную статистику из SQLite."""
    with get_db_connection() as conn:
        stats_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS ok_count,
                AVG(CASE WHEN status = 'success' THEN prediction END) AS avg_price
            FROM prediction_logs
            """
        ).fetchone()

        rows = conn.execute(
            """
            SELECT id, timestamp, model, status, raw_input, features, prediction, error,
                   http_status, duration_ms, model_version
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    records = [dict(row) for row in rows]
    for record in records:
        record["raw_input"] = json.loads(record["raw_input"]) if record["raw_input"] else {}
        record["features"] = json.loads(record["features"]) if record["features"] else None

    stats = {
        "total": stats_row["total"] or 0,
        "ok_count": stats_row["ok_count"] or 0,
        "avg_price": stats_row["avg_price"] or 0,
        **monitoring.request_metrics(records),
    }
    return records, stats


init_db()


def finish_prediction(status_code: int):
    prediction = g.pop("prediction_log", None)
    if prediction is None:
        return

    status = "success" if status_code < 400 and prediction["output_price"] is not None else "error"
    if status == "error" and "error" not in prediction:
        prediction["error"] = f"HTTP {status_code}"

    duration_ms = (perf_counter() - prediction.pop("started")) * 1_000
    try:
        log_prediction(**prediction, status=status, http_status=status_code, duration_ms=duration_ms)
    except sqlite3.Error:
        app.logger.exception("Не удалось записать метрики запроса")


@app.after_request
def record_prediction_response(response):
    finish_prediction(response.status_code)
    return response


@app.teardown_request
def record_unhandled_prediction_error(error):
    if error is not None:
        finish_prediction(500)


# ----------------------------- Маршруты API -----------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.post("/api/chat")
@auth.login_required
def ask_chat():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return {"error": "Ожидается JSON с полем messages."}, 400

    try:
        reply = chat.answer(
            payload.get("messages"),
            model=config.get("OLLAMA_MODEL", "qwen2.5:1.5b"),
            url=config.get("OLLAMA_URL", "http://127.0.0.1:11434"),
        )
    except ValueError as exc:
        return {"error": str(exc)}, 400
    except (HTTPError, ResponseError, ConnectionError, RuntimeError):
        app.logger.exception("Ошибка генерации ответа Ollama")
        return {"error": "Чат временно недоступен. Проверьте Ollama и выбранную модель."}, 503
    return {"reply": reply}


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    g.prediction_log = {"started": perf_counter(), "raw_input": {}, "features": None, "output_price": None}
    if app.config["predictor"] is None:
        app.config["predictor"] = prediction_models.get_predictor(app.config["model_name"])

    predictor = app.config["predictor"]
    g.prediction_log["model_version"] = getattr(predictor, "model_version", None)
    data = request.get_json()
    g.prediction_log["raw_input"] = data or {}
    app.logger.info(f"Request data: {data}")

    try:
        total_meters = float(data["area"])
        floors_count = int(data["total_floors"])
        rooms_1 = int(data["rooms"]) == 1
        rooms_2 = int(data["rooms"]) == 2
        rooms_3 = int(data["rooms"]) == 3
        first_floor = int(data["floor"]) == 1
        last_floor = int(data["floor"]) == floors_count
    except (ValueError, KeyError, TypeError) as exc:
        g.prediction_log["error"] = str(exc)
        return {"status": "error", "data": "Ошибка парсинга данных"}

    features = {
        "total_meters": total_meters,
        "floors_count": floors_count,
        "rooms_1": rooms_1,
        "rooms_2": rooms_2,
        "rooms_3": rooms_3,
        "first_floor": first_floor,
        "last_floor": last_floor,
    }
    g.prediction_log["features"] = features
    row = [features[name] for name in prediction_models.FEATURES]

    try:
        price = predictor([row])[0]
        price = int(price)
    except NotImplementedError as exc:
        app.logger.error(f"Model error: {exc}")
        g.prediction_log["error"] = str(exc)
        return {"status": "error", "data": str(exc)}, 501

    app.logger.info(f"Prediction: {price} | Features: {features}")
    g.prediction_log["output_price"] = price

    return {"status": "success", "data": price}


@app.route("/dashboard")
def dashboard():
    records, stats = get_dashboard_data(limit=100)
    predictor = app.config["predictor"]
    model_version = getattr(predictor, "model_version", None)
    reference = getattr(predictor, "monitoring_reference", None)
    observed = monitoring.feature_distribution(
        record["features"] for record in records
        if model_version and record["model_version"] == model_version and record["status"] == "success"
    )
    return render_template(
        "dash.html",
        records=records,
        stats=stats,
        active_model=app.config.get("model_name", MODEL_NAME),
        model_version=model_version,
        reference=reference,
        observed=observed,
        comparison=monitoring.compare_distributions(reference, observed),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="Имя модели из service/predict.py или путь к сохранённой .pkl модели",
        default=MODEL_NAME,
    )
    args = parser.parse_args()

    app.config["model_name"] = args.model
    app.config["predictor"] = prediction_models.get_predictor(args.model)
    app.logger.info(f"Use model: {args.model}")
    app.run(debug=True, port=5500)
