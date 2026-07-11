"""
Dependency injection: собирает все компоненты.
"""

import logging
from functools import lru_cache

from core.config import get_settings
from core.domain import MicroCategory
from core.use_cases import AnalyzeAdUseCase
from services.analyzer import HybridAnalyzer
from services.catalog import load_categories
from services.drafter import GroundedDraftGenerator

log = logging.getLogger(__name__)


@lru_cache
def get_categories() -> dict[int, MicroCategory]:
    settings = get_settings()
    return load_categories(settings.categories_csv)


@lru_cache
def get_use_case() -> AnalyzeAdUseCase:
    settings = get_settings()
    categories = get_categories()

    analyzer = HybridAnalyzer(
        checkpoints_dir=settings.checkpoints_dir,
        categories=categories,
    )
    draft_generator = GroundedDraftGenerator(
        categories=categories,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        timeout=settings.llm_timeout,
    )
    return AnalyzeAdUseCase(analyzer=analyzer, draft_generator=draft_generator)
