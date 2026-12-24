"""Схемы для эндпоинтов предсказания."""

from pydantic import BaseModel, Field, field_validator

from API.config import N_FEATURES


class PredictRequest(BaseModel):
    """Запрос на предсказание для одной записи.

    features — список признаков строго фиксированной длины (N_FEATURES).
    Порядок признаков должен совпадать с порядком, использованным при обучении:
    колонки cs-training.csv без целевой переменной SeriousDlqin2yrs.
    """

    features: list[float] = Field(
        ...,
        min_length=N_FEATURES,
        max_length=N_FEATURES,
        description=f"Список из {N_FEATURES} признаков",
    )

    @field_validator("features")
    @classmethod
    def check_finite(cls, v: list[float]) -> list[float]:
        import math

        if not all(math.isfinite(x) for x in v):
            raise ValueError("Все признаки должны быть конечными числами")
        return v


class PredictBatchRequest(BaseModel):
    """Запрос на предсказание для нескольких записей сразу."""

    features: list[list[float]] = Field(
        ...,
        min_length=1,
        description="Список записей, каждая длиной N_FEATURES",
    )

    @field_validator("features")
    @classmethod
    def check_shapes(cls, v: list[list[float]]) -> list[list[float]]:
        import math

        for row in v:
            if len(row) != N_FEATURES:
                raise ValueError(
                    f"Каждая запись должна содержать {N_FEATURES} признаков, "
                    f"получено {len(row)}"
                )
            if not all(math.isfinite(x) for x in row):
                raise ValueError("Все признаки должны быть конечными числами")
        return v


class ModelInfo(BaseModel):
    """Информация о зарегистрированной модели."""

    name: str
    family: str  # "sklearn" | "torch"
    description: str = ""


class ModelListResponse(BaseModel):
    models: list[ModelInfo]


class PredictionResult(BaseModel):
    """Результат предсказания для одной записи."""

    model: str
    probability: float = Field(..., ge=0.0, le=1.0)
    prediction: int = Field(..., ge=0, le=1)


class BatchPredictionResult(BaseModel):
    model: str
    probabilities: list[float]
    predictions: list[int]
