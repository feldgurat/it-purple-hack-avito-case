"""
Application configuration via environment variables.
"""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Гибридная модель (двухголовый энкодер + словарь + стекер)
    checkpoints_dir: str = "checkpoints"

    # LLM — только для генерации текстов черновиков.
    # Ключ задаётся через переменную окружения APP_LLM_API_KEY или .env;
    # без ключа сервис работает полностью, черновики собираются rule-based.
    llm_api_key: str = ""
    llm_base_url: str = "https://api.proxyapi.ru/openrouter/v1"
    llm_model: str = "qwen/qwen3-8b"
    llm_timeout: float = 60.0

    # Data
    categories_csv: str = "rnc_mic_key_phrases.csv"

    class Config:
        env_prefix = "APP_"
        env_file = ".env"


@lru_cache
def get_settings() -> Settings:
    return Settings()
