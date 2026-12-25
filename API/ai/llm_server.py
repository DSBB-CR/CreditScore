"""GigaChat-советник по кредитному рейтингу (через официальный SDK gigachat).

Ключи читаются из .env (корень проекта):
    GIGACHAT_CREDENTIALS=<Authorization Key из личного кабинета>
    GIGACHAT_SCOPE=GIGACHAT_API_PERS
    GIGACHAT_VERIFY_SSL_CERTS=false
    GIGACHAT_MODEL=GigaChat
    GIGACHAT_TIMEOUT=120

Установка SDK:
    pip install gigachat
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole

# --- .env: корень проекта (на два уровня выше API/ai/) ---
_BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(_BASE_DIR / ".env")
load_dotenv()

REQUIRED_KEY_VARS = ("GIGACHAT_CREDENTIALS", "GIGACHAT_AUTHORIZATION_KEY", "GIGACHAT_KEY")


def _get_credentials() -> str:
    """Достаёт Authorization Key из окружения с понятной ошибкой при отсутствии."""
    for name in REQUIRED_KEY_VARS:
        val = (os.getenv(name) or "").strip()
        if val:
            if val.lower().startswith("basic "):
                val = val[6:].strip()
            if val:
                return val
    raise RuntimeError(
        "GigaChat: не найден Authorization Key. Добавь в .env строку "
        "GIGACHAT_CREDENTIALS=<ключ из личного кабинета> и перезапусти сервер."
    )


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------
# Схемы
# ---------------------------------------------------------------------------

class GMSCFeatures(BaseModel):
    """Признаки заёмщика (имена как в колонках cs-training.csv, дефисы → '_')."""

    RevolvingUtilizationOfUnsecuredLines: float = Field(..., ge=0)
    age: float = Field(..., ge=0)
    NumberOfTime30_59DaysPastDueNotWorse: float = Field(..., ge=0)
    DebtRatio: float = Field(..., ge=0)
    MonthlyIncome: Optional[float] = Field(default=0.0, ge=0)
    NumberOfOpenCreditLinesAndLoans: float = Field(..., ge=0)
    NumberOfTimes90DaysLate: float = Field(..., ge=0)
    NumberRealEstateLoansOrLines: float = Field(..., ge=0)
    NumberOfTime60_89DaysPastDueNotWorse: float = Field(..., ge=0)
    NumberOfDependents: Optional[float] = Field(default=0.0, ge=0)


class AdviceItem(BaseModel):
    title: str
    text: str
    impact: str = "medium"  # "high" | "medium" | "low"


class AdvisorResponse(BaseModel):
    summary: str
    advice: List[AdviceItem]
    model: str = "GigaChat"


# ---------------------------------------------------------------------------
# Сервис
# ---------------------------------------------------------------------------

class CreditAdvisorService:

    def __init__(self) -> None:
        self._credentials = _get_credentials()
        self._scope = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
        self._model = os.getenv("GIGACHAT_MODEL", "GigaChat-2")
        self._timeout = float(os.getenv("GIGACHAT_TIMEOUT", "120"))
        self._verify = _env_bool("GIGACHAT_VERIFY_SSL_CERTS", default=False)

        self._client = GigaChat(
            credentials=self._credentials,
            scope=self._scope,
            model=self._model,
            timeout=self._timeout,
            verify_ssl_certs=self._verify,
        )

    # ---- Prompt ----

    @staticmethod
    def _build_prompt(f: GMSCFeatures) -> str:
        return (
            "Ты — кредитный аналитик. По анкете заёмщика дай практические советы, "
            "как снизить риск дефолта и повысить шансы на одобрение.\n\n"
            "Анкета (10 признаков Give Me Some Credit):\n"
            f"- RevolvingUtilizationOfUnsecuredLines (доля использования кредитных линий): {f.RevolvingUtilizationOfUnsecuredLines}\n"
            f"- age (возраст): {f.age}\n"
            f"- NumberOfTime30_59DaysPastDueNotWorse (просрочки 30–59 дней): {f.NumberOfTime30_59DaysPastDueNotWorse}\n"
            f"- DebtRatio (долговая нагрузка): {f.DebtRatio}\n"
            f"- MonthlyIncome (ежемесячный доход): {f.MonthlyIncome}\n"
            f"- NumberOfOpenCreditLinesAndLoans (открытые кредиты и линии): {f.NumberOfOpenCreditLinesAndLoans}\n"
            f"- NumberOfTimes90DaysLate (просрочки 90+ дней): {f.NumberOfTimes90DaysLate}\n"
            f"- NumberRealEstateLoansOrLines (кредиты под недвижимость): {f.NumberRealEstateLoansOrLines}\n"
            f"- NumberOfTime60_89DaysPastDueNotWorse (просрочки 60–89 дней): {f.NumberOfTime60_89DaysPastDueNotWorse}\n"
            f"- NumberOfDependents (иждивенцы): {f.NumberOfDependents}\n\n"
                        "Верни СТРОГО JSON без markdown-обёртки:\n"
            '{"summary": "краткий вывод 1–2 предложения если кредитный рейтинг хороший так и скажи", '
            '"advice": [{"title": "короткий заголовок", "text": "что сделать", '
            '"impact": "high|medium|low"}]}\n'
            "Дай 3–5 пунктов, конкретных и выполнимых. Язык — русский.\n"
            "ВАЖНО: в тексте совета и summary НЕ используй технические имена колонок, и нельзя улучшить возраст заёмщика и не трогай иждивенцов"
            "(RevolvingUtilizationOfUnsecuredLines, NumberOfTime30_59DaysPastDueNotWorse и т.п.). "
            "Называй показатели по-человечески: «доля использования кредитных линий», "
            "«просрочки 30–59 дней», «долговая нагрузка», «ежемесячный доход», "
            "«открытые кредиты и линии», «просрочки 90+ дней», «кредиты под недвижимость», "
            "«просрочки 60–89 дней», «иждивенцы», «возраст»."
        )

    # ---- Парсинг ответа ----

    @staticmethod
    def _extract_json(text: str) -> dict:
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise ValueError(f"Не удалось разобрать JSON из ответа GigaChat: {text[:300]}")

    # ---- Публичный метод ----

    def advise(self, features: GMSCFeatures) -> AdvisorResponse:
        chat = Chat(
            messages=[
                Messages(
                    role=MessagesRole.SYSTEM,
                    content="Ты — эксперт по кредитному скорингу. Отвечай только JSON.",
                ),
                Messages(
                    role=MessagesRole.USER,
                    content=self._build_prompt(features),
                ),
            ],
            temperature=0.3,
            max_tokens=1200,
        )

        response = self._client.chat(chat)
        content = response.choices[0].message.content

        parsed = self._extract_json(content)
        summary = str(parsed.get("summary") or "").strip()
        raw_items = parsed.get("advice") or parsed.get("recommendations") or []

        items: List[AdviceItem] = []
        for it in raw_items:
            if not isinstance(it, dict):
                continue
            items.append(AdviceItem(
                title=str(it.get("title") or it.get("name") or "").strip() or "Рекомендация",
                text=str(it.get("text") or it.get("description") or "").strip(),
                impact=str(it.get("impact") or it.get("priority") or "medium").lower(),
            ))

        if not summary and not items:
            raise RuntimeError(f"GigaChat вернул пустой ответ: {content[:300]}")

        return AdvisorResponse(summary=summary, advice=items, model=self._model)