"""
Сервис генерации рекомендаций по кредитному рейтингу.
Принимает 10 признаков GMSC, возвращает структурированные рекомендации.
"""
from typing import Optional
from pydantic import BaseModel, Field

from .llm_client import GigaChatClient, GigaChatConfig



class GMSCFeatures(BaseModel):
    """10 признаков из датасета GiveMeSomeCredit"""
    RevolvingUtilizationOfUnsecuredLines: float = Field(
        ..., description="Коэффициент использования возобновляемых кредитных линий (0-1+)"
    )
    age: int = Field(..., description="Возраст")
    NumberOfTime30_59DaysPastDueNotWorse: int = Field(
        ..., description="Количество просрочек 30-59 дней за 2 года"
    )
    DebtRatio: float = Field(..., description="Отношение долга к доходу")
    MonthlyIncome: Optional[float] = Field(None, description="Ежемесячный доход")
    NumberOfOpenCreditLinesAndLoans: int = Field(
        ..., description="Количество открытых кредитных линий"
    )
    NumberOfTimes90DaysLate: int = Field(..., description="Количество просрочек 90+ дней")
    NumberRealEstateLoansOrLines: int = Field(
        ..., description="Количество ипотечных кредитов"
    )
    NumberOfTime60_89DaysPastDueNotWorse: int = Field(
        ..., description="Количество просрочек 60-89 дней"
    )
    NumberOfDependents: Optional[int] = Field(None, description="Количество иждивенцев")




class Recommendation(BaseModel):
    """Одна рекомендация"""
    priority: int = Field(..., ge=1, le=3, description="Приоритет: 1=высокий, 2=средний, 3=низкий")
    feature: str = Field(..., description="Связанный признак")
    issue: str = Field(..., description="Текущая проблема")
    action: str = Field(..., description="Конкретное действие")
    expected_impact: str = Field(..., description="Ожидаемый эффект")


class AdvisorResponse(BaseModel):
    """Ответ советчика"""
    risk_level: str = Field(..., description="Уровень риска: low/medium/high")
    summary: str = Field(..., description="Краткое резюме")
    recommendations: list[Recommendation] = Field(..., description="Список рекомендаций")




SYSTEM_PROMPT = """Ты — эксперт по кредитному скорингу. На основе 10 признаков заёмщика из датасета GiveMeSomeCredit дай практические рекомендации по улучшению кредитного рейтинга.

Правила:
1. Анализируй каждый признак в контексте кредитного риска.
2. Рекомендации должны быть конкретными и выполнимыми (не общие фразы).
3. Приоритет: 1 = критично, 2 = важно, 3 = желательно.
4. Учитывай взаимосвязи: например, высокий DebtRatio при низком MonthlyIncome — особенно опасен.
5. Если MonthlyIncome отсутствует, отметь это как ограничение анализа.

Отвечай строго в формате JSON:
{
  "risk_level": "low|medium|high",
  "summary": "краткое резюме (2-3 предложения)",
  "recommendations": [
    {
      "priority": 1,
      "feature": "название признака",
      "issue": "что не так",
      "action": "что сделать",
      "expected_impact": "ожидаемый эффект"
    }
  ]
}"""


def build_user_prompt(features: GMSCFeatures) -> str:
    """Собрать пользовательский промпт из 10 признаков"""
    return f"""Проанализируй следующие 10 признаков заёмщика:

1. RevolvingUtilizationOfUnsecuredLines (использование кредитных линий): {features.RevolvingUtilizationOfUnsecuredLines:.2f}
2. age (возраст): {features.age}
3. NumberOfTime30-59DaysPastDueNotWorse (просрочки 30-59 дней): {features.NumberOfTime30_59DaysPastDueNotWorse}
4. DebtRatio (долг/доход): {features.DebtRatio:.2f}
5. MonthlyIncome (ежемесячный доход): {features.MonthlyIncome if features.MonthlyIncome is not None else "не указан"}
6. NumberOfOpenCreditLinesAndLoans (открытые кредитные линии): {features.NumberOfOpenCreditLinesAndLoans}
7. NumberOfTimes90DaysLate (просрочки 90+ дней): {features.NumberOfTimes90DaysLate}
8. NumberRealEstateLoansOrLines (ипотечные кредиты): {features.NumberRealEstateLoansOrLines}
9. NumberOfTime60-89DaysPastDueNotWorse (просрочки 60-89 дней): {features.NumberOfTime60_89DaysPastDueNotWorse}
10. NumberOfDependents (иждивенцы): {features.NumberOfDependents if features.NumberOfDependents is not None else "не указано"}

Дай рекомендации по улучшению кредитного рейтинга."""




class CreditAdvisorService:
    """Сервис-советчик по кредитному рейтингу"""

    def __init__(self, config: Optional[GigaChatConfig] = None):
        self.client = GigaChatClient(config)

    def advise(self, features: GMSCFeatures) -> AdvisorResponse:
        """
        Получить рекомендации по 10 признакам.
        Использует структурированный вывод GigaChat для гарантии JSON.
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(features)},
        ]

        response_format = {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {
                    "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
                    "summary": {"type": "string"},
                    "recommendations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "priority": {"type": "integer", "minimum": 1, "maximum": 3},
                                "feature": {"type": "string"},
                                "issue": {"type": "string"},
                                "action": {"type": "string"},
                                "expected_impact": {"type": "string"},
                            },
                            "required": ["priority", "feature", "issue", "action", "expected_impact"],
                        },
                    },
                },
                "required": ["risk_level", "summary", "recommendations"],
            },
        }

        raw = self.client.chat(
            messages=messages,
            temperature=0.3,
            max_tokens=1500,
            response_format=response_format,
        )


        import json
        parsed = json.loads(raw)
        return AdvisorResponse(**parsed)

    def close(self):
        self.client.close()