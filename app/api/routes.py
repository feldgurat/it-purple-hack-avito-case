"""
Presentation layer: FastAPI routes.
"""

from fastapi import APIRouter, Depends

from api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    DraftResponse,
    CategoryResponse,
    HealthResponse,
)
from api.dependencies import get_use_case, get_categories
from core.config import get_settings
from core.domain import AdListing, MicroCategory
from core.use_cases import AnalyzeAdUseCase

router = APIRouter()


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Анализ объявления",
    description="Определяет микрокатегории, решает нужно ли создавать черновики, генерирует тексты.",
)
async def analyze(
    request: AnalyzeRequest,
    use_case: AnalyzeAdUseCase = Depends(get_use_case),
):
    ad = AdListing(
        source_mc_id=request.source_mc_id,
        source_mc_title=request.source_mc_title,
        title=request.title,
        description=request.description,
    )

    response = use_case.execute(ad)
    result = response.result

    return AnalyzeResponse(
        detected_mc_ids=result.detected_mc_ids,
        should_split=result.should_split,
        split_mc_ids=result.split_mc_ids,
        drafts=[
            DraftResponse(mc_id=d.mc_id, mc_title=d.mc_title, text=d.text)
            for d in result.drafts
        ],
        confidence=result.confidence,
        elapsed_seconds=response.elapsed_seconds,
    )


@router.get(
    "/categories",
    response_model=list[CategoryResponse],
    summary="Справочник микрокатегорий",
)
async def list_categories(
    categories: dict[int, MicroCategory] = Depends(get_categories),
):
    return [
        CategoryResponse(
            mc_id=mc.mc_id,
            title=mc.title,
            key_phrases=mc.key_phrases,
        )
        for mc in categories.values()
    ]


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Проверка состояния сервиса",
)
async def health():
    return HealthResponse(
        status="ok",
        detector_loaded=True,
        llm_available=bool(get_settings().llm_api_key),
    )
