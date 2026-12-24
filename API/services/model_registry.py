"""Реестр зарегистрированных моделей.

Модели регистрируются по имени. Каждая модель должна реализовывать
интерфейс predict_proba(X: np.ndarray) -> np.ndarray (вероятности класса 1).

Сюда удобно подключать новые модели из папки models/ — достаточно
написать тонкую обёртку (adapter) и зарегистрировать её здесь.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np


class ModelAdapter(Protocol):
    """Контракт, которому должна удовлетворять модель для API."""

    name: str

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Возвращает вероятности положительного класса для каждой записи."""
        ...


# Реестр: имя -> фабрика/загрузчик модели
_REGISTRY: dict[str, Callable[[], ModelAdapter]] = {}


def register(name: str, factory: Callable[[], ModelAdapter]) -> None:
    """Регистрирует модель с именем name."""
    _REGISTRY[name] = factory


def available_models() -> list[str]:
    return sorted(_REGISTRY.keys())


def get_model(name: str) -> ModelAdapter:
    """Возвращает экземпляр модели (загружает при первом обращении)."""
    if name not in _REGISTRY:
        raise KeyError(f"Модель '{name}' не зарегистрирована. Доступны: {available_models()}")
    return _REGISTRY[name]()
