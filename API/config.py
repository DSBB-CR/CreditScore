"""Настройки REST API приложения."""

from pathlib import Path

# Корневая директория проекта (на уровень выше API/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Папка с моделями (обучение/архитектуры)
MODELS_DIR = BASE_DIR / "models"

# Папка для сохранённых (обученных) артефактов моделей
ARTIFACTS_DIR = BASE_DIR / "API" / "artifacts"

# Куда класть загруженные из cs-training.csv бандлы
BUNDLES_DIR = ARTIFACTS_DIR / "bundles"

# Данные для обучения (используются для демо-загрузки моделей)
TRAIN_CSV = MODELS_DIR / "data" / "GiveMeSomeCredit" / "cs-training.csv"

# Число признаков, которое ожидают модели (после обработки в training.py)
N_FEATURES = 10

# Бюджет на шум/переменные в исходном запросе не нужен — оставляем структуру чистым.
def ensure_dirs() -> None:
    """Гарантирует наличие служебных директорий."""
    BUNDLES_DIR.mkdir(parents=True, exist_ok=True)
