"""Обучение модели на выгрузках Домклика с трекингом в MLflow."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocess import main as preprocess_data
from service.monitoring import REFERENCE_ARTIFACT, feature_distribution
from service.predict import FEATURES, baseline_const

TARGET_COL = "price"
FEATURE_COLS = list(FEATURES)
RAW_FEATURE_COLS = {"area", "total_floors", "rooms", "floor"}

PARAMS = {
    "model": "ridge",          # "linear" | "ridge"
    "alpha": 100,              # только для ridge
    "test_size": 0.2,
    "random_state": 42,
    "log_target": True,        # обучать на log1p(price), предсказывать в рублях
}

EXPERIMENT_NAME = "domclick_price_regression"
REGISTERED_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "LinReg")
CHAMPION_TAG = os.getenv("CHAMPION_TAG", "champion")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")


# ----------------------------- Загрузка данных -----------------------------
def load_data(path: str | Path) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Не найден CSV: {path}. Сначала запустите python preprocess.py.")

    df = pd.read_csv(path)
    print(f"Загружено строк: {len(df)}")
    print(f"Колонки: {list(df.columns)}")

    if RAW_FEATURE_COLS <= set(df.columns) and not set(FEATURE_COLS) <= set(df.columns):
        df = df.dropna(subset=list(RAW_FEATURE_COLS))
        df = df[df["floor"].between(1, df["total_floors"]) & df["rooms"].ge(0)].copy()
        df["total_meters"] = df["area"]
        df["floors_count"] = df["total_floors"]
        for rooms in (1, 2, 3):
            df[f"rooms_{rooms}"] = df["rooms"].eq(rooms)
        df["first_floor"] = df["floor"].eq(1)
        df["last_floor"] = df["floor"].eq(df["total_floors"])

    missing = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют колонки: {missing}")

    selected = FEATURE_COLS + [TARGET_COL]
    if "address" in df:
        selected.append("address")
    df = df[selected].copy()
    before = len(df)
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])
    df = df[(df[TARGET_COL] > 0) & (df["total_meters"] > 0) & (df["floors_count"] >= 1)]
    print(f"После чистки: {len(df)} (удалено {before - len(df)})")

    if len(df) < 50:
        raise ValueError("Слишком мало данных для обучения (<50 строк).")

    # Выравниваем типы данных под то, что присылает Flask-сервис
    df["total_meters"] = df["total_meters"].astype("float64")
    df["floors_count"] = df["floors_count"].astype("int64")
    for col in ("rooms_1", "rooms_2", "rooms_3"):
        df[col] = df[col].astype("int64")
    for col in ("first_floor", "last_floor"):
        df[col] = df[col].astype(bool)

    return df


def split_data(df: pd.DataFrame):
    if "address" in df and df["address"].notna().any():
        groups = (df["address"].str.casefold().str.strip()
                  .str.replace("ё", "е").str.replace(r"\s*,\s*", ",", regex=True)
                  .str.replace(r"\s+", " ", regex=True))
        if groups.isna().any() or groups.eq("").any() or groups.nunique() < 2:
            raise ValueError("Для разделения по домам нужны адреса всех строк и минимум два разных дома.")
        splitter = GroupShuffleSplit(test_size=PARAMS["test_size"], random_state=PARAMS["random_state"])
        train_idx, test_idx = next(splitter.split(df, groups=groups))
        return df.iloc[train_idx], df.iloc[test_idx], groups.iloc[train_idx], "group_by_address"

    train_df, test_df = train_test_split(
        df, test_size=PARAMS["test_size"], random_state=PARAMS["random_state"],
    )
    return train_df, test_df, None, "random"


# ----------------------------- Модель -----------------------------
def build_model(params: dict):
    if params["model"] == "ridge":
        reg = Ridge(alpha=params["alpha"], random_state=params["random_state"])
    else:
        reg = LinearRegression()

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", reg),
    ])

    if params["log_target"]:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return pipe


# ----------------------------- Метрики -----------------------------
def evaluate(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


def fit_model(X_train, y_train, groups):
    model = build_model(PARAMS)
    cv_folds = 0 if groups is None else min(5, groups.nunique())
    if PARAMS["model"] != "ridge" or cv_folds < 2:
        return model.fit(X_train, y_train), PARAMS["alpha"], {}

    alpha_key = "regressor__regressor__alpha" if PARAMS["log_target"] else "regressor__alpha"
    search = GridSearchCV(
        model, {alpha_key: (1.0, 10.0, PARAMS["alpha"])},
        scoring="neg_mean_absolute_error", cv=GroupKFold(n_splits=cv_folds),
    )
    search.fit(X_train, y_train, groups=groups)
    return search.best_estimator_, search.best_params_[alpha_key], {"cv_mae": -search.best_score_}


def checked_dvc_hash() -> str:
    status = subprocess.run(
        ["dvc", "status", "--json", "data.dvc"], stdout=subprocess.PIPE, text=True, check=True,
    )
    if json.loads(status.stdout):
        raise ValueError("Каталог data/ отличается от data.dvc. Восстановите нужную версию через DVC.")

    return yaml.safe_load(Path("data.dvc").read_text(encoding="utf-8"))["outs"][0]["md5"]


def load_training_data(csv_source: str | Path | None):
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "raw_features.csv"
        if csv_source:
            shutil.copyfile(csv_source, csv_path)
            data_params = {"training_data_source": "external_csv"}
        else:
            dvc_hash = checked_dvc_hash()
            preprocess_data(folder="data", out_dir=tmp, out_name=csv_path.name, strict=True)
            if checked_dvc_hash() != dvc_hash:
                raise ValueError("Версия данных изменилась во время подготовки CSV. Повторите запуск.")
            data_params = {"training_data_source": "dvc", "source_dvc_hash": dvc_hash}

        with csv_path.open("rb") as csv:
            data_params["training_csv_sha256"] = hashlib.file_digest(csv, "sha256").hexdigest()
        return load_data(csv_path), data_params


def train():
    df, data_params = load_training_data(os.getenv("TRAIN_DATA_PATH"))
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    train_df, test_df, groups, split_strategy = split_data(df)
    X_train, X_test = train_df[FEATURE_COLS], test_df[FEATURE_COLS]
    y_train, y_test = train_df[TARGET_COL].astype("float64"), test_df[TARGET_COL].astype("float64")

    with mlflow.start_run(run_name=f"{PARAMS['model']}_{split_strategy}") as run:
        model, alpha, cv_metrics = fit_model(X_train, y_train, groups)
        mlflow.log_params({
            "model": PARAMS["model"],
            "alpha": alpha,
            "test_size": PARAMS["test_size"],
            "random_state": PARAMS["random_state"],
            "log_target": PARAMS["log_target"],
            "split_strategy": split_strategy,
            "n_samples": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "features": ",".join(FEATURE_COLS),
            **data_params,
        })
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if revision.returncode == 0:
            mlflow.set_tag("git_commit", revision.stdout.strip())

        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        train_metrics = evaluate(y_train, y_pred_train)
        test_metrics = evaluate(y_test, y_pred_test)
        baseline_metrics = {
            "test_median_mae": mean_absolute_error(y_test, np.full(len(y_test), y_train.median())),
            "test_constant_mae": mean_absolute_error(y_test, baseline_const()(X_test.values)),
        }

        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metrics({**baseline_metrics, **cv_metrics})
        mlflow.log_dict(feature_distribution(X_train.to_dict("records")), REFERENCE_ARTIFACT)

        print("\nМетрики на train:", train_metrics)
        print("Метрики на test: ", test_metrics)
        print("MAE базовых прогнозов:", baseline_metrics)

        fitted_pipe = model.regressor_ if PARAMS["log_target"] else model
        reg = fitted_pipe.named_steps["regressor"]
        if hasattr(reg, "coef_"):
            coefs = dict(zip(
                FEATURE_COLS, map(float, reg.coef_), strict=False))
            mlflow.log_dict(coefs, "coefficients.json")
            print("Коэффициенты (на стандартизованных признаках):", coefs)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_test.head(3),
            registered_model_name=REGISTERED_MODEL_NAME,
        )

        version = model_info.registered_model_version
        with tempfile.TemporaryDirectory() as tmp:
            pred_path = os.path.join(tmp, "test_predictions.csv")
            pd.DataFrame({
                **{c: X_test[c].values for c in FEATURE_COLS},
                "y_true": y_test.values,
                "y_pred": y_pred_test,
                "abs_error": np.abs(y_test.values - y_pred_test),
            }).to_csv(pred_path, index=False)
            mlflow.log_artifact(pred_path, artifact_path="predictions")

        if test_metrics["mae"] < baseline_metrics["test_median_mae"]:
            client = MlflowClient()
            client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_TAG, version)
            client.set_model_version_tag(REGISTERED_MODEL_NAME, version, "stage", CHAMPION_TAG)
            print(f"Алиас '{CHAMPION_TAG}' назначен версии {version}.")
        else:
            print(f"Версия {version} зарегистрирована. Алиас '{CHAMPION_TAG}' сохранён без изменений.")

        print(f"\nMLflow run_id: {run.info.run_id}")
        print(f"Модель в реестре: {REGISTERED_MODEL_NAME} v{version}")


if __name__ == "__main__":
    train()
