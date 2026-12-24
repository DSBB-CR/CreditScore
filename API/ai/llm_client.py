"""
GigaChat API клиент.
Отвечает за: OAuth аутентификацию, построение запросов, обработку ответов.
"""
import os
import uuid
import time
from typing import Optional

import httpx
from pydantic import BaseModel, Field


class GigaChatConfig(BaseModel):
    """Конфигурация GigaChat"""
    base_url: str = Field(default="https://api.giga.chat/v1")
    auth_url: str = Field(default="https://ngw.devices.sberbank.ru:9443/api/v2/oauth")
    credentials: str = Field(default_factory=lambda: os.getenv("GIGACHAT_CREDENTIALS", ""))
    scope: str = Field(default="GIGACHAT_API_PERS")
    model: str = Field(default="GigaChat-2-Lite")
    timeout: float = Field(default=60.0)
    verify_ssl: bool = Field(default=False)  


class GigaChatClient:
    """
    Синхронный клиент GigaChat.
    Автоматически управляет access_token (обновление по истечении срока).
    """

    def __init__(self, config: Optional[GigaChatConfig] = None):
        self.config = config or GigaChatConfig()
        self._access_token: Optional[str] = None
        self._token_expires_at: float = 0
        self._http = httpx.Client(
            timeout=self.config.timeout,
            verify=self.config.verify_ssl,
        )

    def _get_token(self) -> str:
        """Получить/обновить access_token (действителен 30 минут)"""
        if self._access_token and time.time() < self._token_expires_at - 60:
            return self._access_token

        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "RqUID": str(uuid.uuid4()),
            "Authorization": f"Basic {self.config.credentials}",
        }
        data = {"scope": self.config.scope}

        resp = self._http.post(self.config.auth_url, headers=headers, data=data)
        resp.raise_for_status()
        payload = resp.json()

        self._access_token = payload["access_token"]

        self._token_expires_at = payload["expires_at"] / 1000.0
        return self._access_token

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 1500,
        response_format: Optional[dict] = None,
    ) -> str:
        """
        Отправить запрос к GigaChat.

        Args:
            messages: [{"role": "system"|"user"|"assistant", "content": "..."}]
            temperature: 0.3 для стабильных рекомендаций
            max_tokens: максимум токенов ответа
            response_format: опционально, для структурированного вывода
                              например {"type": "json_schema", "schema": {...}}

        Returns:
            текст ответа модели
        """
        token = self._get_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        body = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            body["response_format"] = response_format

        resp = self._http.post(
            f"{self.config.base_url}/chat/completions",
            headers=headers,
            json=body,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def close(self):
        self._http.close()