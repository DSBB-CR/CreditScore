"""Адаптеры, связывающие модели из папки models/ с REST API.

Каждый адаптер:
  - знает, как загрузить обученную модель из артефактов;
  - реализует predict_proba(X) -> np.ndarray вероятностей класса 1;
  - при отсутствии артефактов умеет поднять модель на демо-данных
    (models/GiveMeSomeCredit/cs-training.csv), чтобы API сразу работало.
"""

from __future__ import annotations

import joblib
import numpy as np
from pathlib import Path

from API.config import ARTIFACTS_DIR, TRAIN_CSV, N_FEATURES
from API.services.model_registry import register


# --------------------------------------------------------------------------
# Общие утилиты загрузки артефактов
# --------------------------------------------------------------------------

def _artifact_path(model_name: str) -> Path:
    return ARTIFACTS_DIR / f"{model_name}.joblib"


def _load_or_train_sklearn(model_name: str) -> tuple:
    """Возвращает (модель, imputer, scaler) — обученные или загруженные."""
    artifact = _artifact_path(model_name)
    if artifact.exists():
        bundle = joblib.load(artifact)
        return bundle["model"], bundle["imputer"], bundle["scaler"]

    # Демо-обучение: строим пайплайн на данных GiveMeSomeCredit
    from models.training import load_and_prepare

    X_train, _X_val, y_train, _y_val, imputer, scaler = load_and_prepare(TRAIN_CSV)
    if model_name == "logistic_regression":
        from models.alg_ML.alg_ML import model_lg_regres as model
    elif model_name == "random_forest":
        from models.alg_ML.alg_ML import model_rand_tree as model
    else:
        raise ValueError(f"Неизвестная sklearn-модель: {model_name}")

    model.fit(X_train, y_train)
    _save_bundle(model_name, model, imputer, scaler)
    return model, imputer, scaler


def _save_bundle(model_name: str, model, imputer, scaler) -> None:
    artifact = _artifact_path(model_name)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "imputer": imputer, "scaler": scaler},
        artifact,
    )


class _SklearnAdapter:
    """Адаптер для моделей scikit-learn (логистическая регрессия, случайный лес)."""

    name: str

    def __init__(self, name: str):
        self.name = name
        self._model, self._imputer, self._scaler = None, None, None

    def _ensure_loaded(self):
        if self._model is None:
            self._model, self._imputer, self._scaler = _load_or_train_sklearn(self.name)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._ensure_loaded()
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != N_FEATURES:
            raise ValueError(f"Ожидается {N_FEATURES} признаков, получено {X.shape[1]}")
        X = self._imputer.transform(X)
        X = self._scaler.transform(X)
        return self._model.predict_proba(X)[:, 1]


class _TorchMLPAdapter:
    """Адаптер для CreditScoringMLP (PyTorch)."""

    name: str

    def __init__(self, name: str, weights_path: str | None = None):
        self.name = name
        self._weights_path = weights_path
        self._model, self._imputer, self._scaler = None, None, None

    def _ensure_loaded(self):
        if self._model is not None:
            return

        import torch

        from models.CreditScoringMLP.CreditScoringMLP import CreditScoringMLP
        from models.training import load_and_prepare, predict_proba, train_model

        # Артефакт с весами MLP
        if self._weights_path and Path(self._weights_path).exists():
            state = torch.load(self._weights_path, map_location="cpu")
            self._model = CreditScoringMLP(n_features=N_FEATURES)
            self._model.load_state_dict(state)
            # imputer/scaler берём из sklearn-бандла (они общие для данных)
            bundle = joblib.load(_artifact_path("logistic_regression"))
            self._imputer = bundle["imputer"]
            self._scaler = bundle["scaler"]
            return

        # Демо-обучение MLP (дёшево, чтобы API сразу работало)
        X_train, X_val, y_train, y_val, imputer, scaler = load_and_prepare(TRAIN_CSV)
        model, _auc = train_model(X_train, y_train, X_val, y_val, epochs=5)
        self._model = model
        self._imputer, self._scaler = imputer, scaler

        # Сохраняем веса, чтобы не переобучать при каждом запуске
        weights = ARTIFACTS_DIR / f"{self.name}.pt"
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), weights)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._ensure_loaded()
        import torch

        from models.training import predict_proba as _torch_predict

        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != N_FEATURES:
            raise ValueError(f"Ожидается {N_FEATURES} признаков, получено {X.shape[1]}")
        X = self._imputer.transform(X)
        X = self._scaler.transform(X).astype(np.float32)
        return _torch_predict(self._model, X)


# --------------------------------------------------------------------------
# Регистрация моделей
# --------------------------------------------------------------------------

register("logistic_regression", lambda: _SklearnAdapter("logistic_regression"))
register("random_forest", lambda: _SklearnAdapter("random_forest"))
register("credit_scoring_mlp", lambda: _TorchMLPAdapter("credit_scoring_mlp"))
