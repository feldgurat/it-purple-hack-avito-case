"""

Запуск:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

Swagger UI:
    http://localhost:8000/docs
"""

import logging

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
        "1. BERT multi-label → detectedMcIds\n"
        "2. LLM → shouldSplit\n"
        "3. LLM → тексты черновиков"
    ),
    version="1.0.0",
)

app.include_router(router, prefix="/api/v1", tags=["analysis"])
