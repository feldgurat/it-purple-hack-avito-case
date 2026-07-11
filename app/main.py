"""

Запуск из каталога app/:
    uvicorn main:app --host 0.0.0.0 --port 8000

Swagger UI:
    http://localhost:8000/docs
"""

import logging
import sys
from pathlib import Path

# ml-пакет (модель, словарный матчер, стекинг) лежит в корне репозитория
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI

from api.routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)

app = FastAPI(
    title="Avito Ad Splitter",
    description=(
        "Автоматическое выделение самостоятельных услуг и генерация черновиков объявлений.\n\n"
        "**Пайплайн:**\n"
        "1. Ансамбль двухголовых энкодеров + словарь ключевых фраз → detectedMcIds\n"
        "2. Логистический стекер → shouldSplit\n"
        "3. splitMcIds = detected − исходная категория\n"
        "4. LLM (заземлённая на фрагментах исходного текста) → тексты черновиков"
    ),
    version="2.0.0",
)

app.include_router(router, prefix="/api/v1", tags=["analysis"])
