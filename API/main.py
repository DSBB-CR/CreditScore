"""REST API приложение для работы с ML-моделями из папки models/.

Запуск:
    uvicorn API.main:app --reload

Веб-интерфейс: http://127.0.0.1:8000/  (редирект на /ui)
Документация (Swagger): http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from API.config import BASE_DIR, ensure_dirs
from API.routers import models, predict
from API.services import adapters  # noqa: F401  (регистрирует модели в реестре)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_dirs()
    yield


app = FastAPI(
    title="Credit Scoring ML API",
    description=(
        "REST API для взаимодействия с ML-моделями из папки models/.\n\n"
        "Доступные модели: logistic_regression, random_forest, credit_scoring_mlp.\n"
        "Каждая запись — 10 признаков (колонки cs-training.csv без SeriousDlqin2yrs)."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# CORS — чтобы фронтенды могли обращаться к API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Монтируем роутеры
app.include_router(models.router)
app.include_router(predict.predict_router)
app.include_router(predict.advisor_router)


# ---------------------------------------------------------------------------
# Веб-интерфейс (папка API/static: index.html, style.css, app.js)
# ---------------------------------------------------------------------------

STATIC_DIR = BASE_DIR / "API" / "static" / "v2"


@app.get("/", tags=["health"], summary="Веб-интерфейс (редирект на /ui)", include_in_schema=False)
def root():
    return RedirectResponse(url="/ui/")


@app.get("/info", tags=["health"], summary="Информация об API")
def info():
    from API.services.model_registry import available_models

    return {
        "status": "ok",
        "message": "Credit Scoring ML API",
        "available_models": available_models(),
    }


@app.get("/health", tags=["health"], summary="Healthcheck")
def health():
    return {"status": "ok"}


# Статика монтируется последней, чтобы не перекрывать маршруты API
app.mount("/ui", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
