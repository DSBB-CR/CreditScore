from fastapi import APIRouter, HTTPException
import numpy as np

from API.schemas.predict import (
    PredictRequest, PredictBatchRequest, PredictionResult, BatchPredictionResult,
)
from API.services.model_registry import available_models, get_model
from ..ai.llm_server import GMSCFeatures, CreditAdvisorService, AdvisorResponse

advisor_router = APIRouter(tags=["advisor"])
predict_router = APIRouter(prefix="/predict", tags=["predict"])

_advisor = CreditAdvisorService()


@advisor_router.post("/advise", response_model=AdvisorResponse)
async def advise_credit(features: GMSCFeatures):
    try:
        return _advisor.advise(features)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"GigaChat error: {e}")


def _load_model(model_name: str):
    if model_name not in available_models():
        raise HTTPException(
            status_code=404,
            detail=f"Модель '{model_name}' не найдена. Доступны: {available_models()}",
        )
    try:
        return get_model(model_name)
    except Exception as exc:  # pragma: no cover - ошибки загрузки
        raise HTTPException(status_code=500, detail=f"Ошибка загрузки модели: {exc}") from exc


@advisor_router.post("/advise", response_model=AdvisorResponse)
async def advise_credit(features: GMSCFeatures):
    """Получить рекомендации по улучшению кредитного рейтинга"""
    try:
        return _advisor.advise(features)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"GigaChat error: {e}")


@predict_router.post("/{model_name}", response_model=PredictionResult, summary="Предсказание по одной записи")
def predict_one(model_name: str, req: PredictRequest) -> PredictionResult:
    model = _load_model(model_name)
    X = np.asarray([req.features], dtype=np.float32)
    try:
        prob = float(model.predict_proba(X)[0])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictionResult(
        model=model_name,
        probability=prob,
        prediction=1 if prob >= 0.5 else 0,
    )


@predict_router.post("/{model_name}/batch", response_model=BatchPredictionResult, summary="Предсказание по батчу записей")
def predict_batch(model_name: str, req: PredictBatchRequest) -> BatchPredictionResult:
    model = _load_model(model_name)
    X = np.asarray(req.features, dtype=np.float32)
    try:
        probs = model.predict_proba(X)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return BatchPredictionResult(
        model=model_name,
        probabilities=[float(p) for p in probs],
        predictions=[1 if p >= 0.5 else 0 for p in probs],
    )
