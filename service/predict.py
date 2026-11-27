"""Модели предсказания стоимости квартиры.

Каждая модель — функция, которая принимает матрицу признаков X
(список строк в порядке FEATURES) и возвращает последовательность цен.

Чтобы добавить новую модель, достаточно объявить функцию и зарегистрировать
её в MODELS — она сразу станет доступна через `--model` и `MODEL_NAME`.

Дополнительно поддерживается загрузка «чемпионской» модели:
  * из MLflow Model Registry по тегу CHAMPION_TAG (если заданы
    MLFLOW_TRACKING_URI и MLFLOW_MODEL_NAME);
  * либо из локального .pkl-файла (CHAMPION_PATH, models/champion.pkl,
    service/models/champion.pkl).
"""
import logging
import os

import joblib

logger = logging.getLogger(__name__)

FEATURES = (
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
)


def baseline_const():
    def const_predictor(X):
        return [10_000_000 for _ in X]
    return const_predictor


def lin_reg(X):
    raise NotImplementedError("lin_reg ещё не обучена")


# ---------------------------------------------------------------------------
# Загрузка champion-модели
# ---------------------------------------------------------------------------

CHAMPION_TAG = os.getenv("CHAMPION_TAG", "champion")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME")
CHAMPION_PATH = os.getenv("CHAMPION_PATH")


def _load_champion_from_mlflow():
    """Пытается загрузить модель с тегом champion из MLflow Registry."""
    if not MLFLOW_TRACKING_URI or not MLFLOW_MODEL_NAME:
        return None
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError:
        logger.warning("mlflow не установлен, пропускаем загрузку champion-модели")
        return None

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    versions = client.search_model_versions(f"name='{MLFLOW_MODEL_NAME}'")
    champion_versions = []
    for v in versions:
        tags = client.get_model_version(v.version).tags
        if tags.get("stage") == CHAMPION_TAG or tags.get(CHAMPION_TAG) == "true":
            champion_versions.append(v)

    if not champion_versions:
        logger.warning(
            "Модель '%s' с тегом '%s' не найдена в MLflow",
            MLFLOW_MODEL_NAME, CHAMPION_TAG,
        )
        return None

    champion = max(champion_versions, key=lambda v: int(v.version))
    model_uri = f"models:/{MLFLOW_MODEL_NAME}/{champion.version}"
    logger.info("Загружаем champion-модель из MLflow: %s", model_uri)
    loaded = mlflow.pyfunc.load_model(model_uri)
    return loaded.predict


def _load_champion_from_file():
    """Fallback: ищет локальный .pkl champion-модели."""
    candidates = [
        CHAMPION_PATH,
        os.path.join("models", f"{CHAMPION_TAG}.pkl"),
        os.path.join("service", "models", f"{CHAMPION_TAG}.pkl"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            logger.info("Загружаем champion-модель из файла: %s", path)
            return joblib.load(path).predict
    return None


def mlflow_champion():
    predictor = _load_champion_from_mlflow() or _load_champion_from_file()
    if predictor is None:
        raise RuntimeError(
            "Не удалось загрузить champion-модель из MLflow или файла"
        )
    return predictor

# ---------------------------------------------------------------------------
# Публичный API
# ---------------------------------------------------------------------------

MODELS = {
    "baseline_const": baseline_const,
    "lin_reg": lin_reg,
    "mlflow_champion": mlflow_champion
}

def get_predictor(name):
    """Возвращает предиктор по имени модели.
    """
    if name in MODELS:
        model_loader = MODELS[name]
        model = model_loader()
        return model
    else:
        raise RuntimeError("Predictor name is not allowed")
