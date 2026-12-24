"""Эндпоинты для управления моделями (реестр, информация)."""

from fastapi import APIRouter, HTTPException

from API.schemas.predict import ModelInfo, ModelListResponse
from API.services.model_registry import available_models, get_model

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=ModelListResponse, summary="Список доступных моделей")
def list_models() -> ModelListResponse:
    models = [
        ModelInfo(
            name=name,
            family=_family_of(name),
            description=_describe(name),
        )
        for name in available_models()
    ]
    return ModelListResponse(models=models)


@router.get("/{model_name}", response_model=ModelInfo, summary="Информация о модели")
def get_model_info(model_name: str) -> ModelInfo:
    if model_name not in available_models():
        raise HTTPException(status_code=404, detail=f"Модель '{model_name}' не найдена")
    return ModelInfo(
        name=model_name,
        family=_family_of(model_name),
        description=_describe(model_name),
    )


def _family_of(name: str) -> str:
    if name == "credit_scoring_mlp":
        return "torch"
    return "sklearn"


def _describe(name: str) -> str:
    descriptions = {
        "logistic_regression": (
            "Логистическая регрессия (sklearn) для кредитного скоринга. "
            "Признаки: колонки cs-training.csv без SeriousDlqin2yrs."
        ),
        "random_forest": (
            "Случайный лес (sklearn) для кредитного скоринга. "
            "Признаки: колонки cs-training.csv без SeriousDlqin2yrs."
        ),
        "credit_scoring_mlp": (
            "Многослойный перцептрон (PyTorch, CreditScoringMLP) для кредитного скоринга."
        ),
    }
    return descriptions.get(name, "")
