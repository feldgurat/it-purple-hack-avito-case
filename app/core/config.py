"""
Application configuration via environment variables.
"""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # BERT models
    detector_checkpoint: str = "checkpoints_mcids/ai-forever-sbert_large_nlu_ru_best.pt"
    detector_model_name: str = "ai-forever/sbert_large_nlu_ru"

    split_mcids_checkpoint: str = "checkpoints_split_mcids/ai-forever-sbert_large_nlu_ru_best.pt"
    split_mcids_model_name: str = "ai-forever/sbert_large_nlu_ru"

    # LLM
    llm_api_key: str = "sk-TU8mueFTsdNCIV6lTreVINojDhsYqvip"
    llm_base_url: str = "https://api.proxyapi.ru/openrouter/v1"
    llm_model: str = "qwen/qwen3-8b"

    # Data
    categories_csv: str = "rnc_mic_key_phrases.csv"

    # Inference
    bert_max_len: int = 512
    bert_threshold: float = 0.5

    class Config:
        env_prefix = "APP_"
        env_file = ".env"


@lru_cache
def get_settings() -> Settings:
    return Settings()
