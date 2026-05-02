"""
Dependency injection: собирает все компоненты.
"""

import os
import logging
from functools import lru_cache

from core.config import get_settings
from core.domain import MicroCategory
from core.use_cases import AnalyzeAdUseCase
from services.catalog import load_categories
from services.detector import BertCategoryDetector
from services.splitter import LlmSplitDecider
from services.split_categories import (
    RuleBasedSplitCategoryDetector
)
from services.drafter import LlmDraftGenerator, StubDraftGenerator

log = logging.getLogger(__name__)


@lru_cache
def get_categories() -> dict[int, MicroCategory]:
    settings = get_settings()
    return load_categories(settings.categories_csv)


@lru_cache
def get_use_case() -> AnalyzeAdUseCase:
    settings = get_settings()
    categories = get_categories()

    # 1. Category detector (BERT)
    if os.path.exists(settings.detector_checkpoint):
        log.info(f"Loading detector from {settings.detector_checkpoint}")
        detector = BertCategoryDetector(
            checkpoint_path=settings.detector_checkpoint,
            model_name=settings.detector_model_name,
            max_len=settings.bert_max_len,
            threshold=settings.bert_threshold,
        )
    else:
        log.warning(f"Detector checkpoint not found: {settings.detector_checkpoint}")
        raise FileNotFoundError(
            f"Detector checkpoint not found: {settings.detector_checkpoint}. "
            "Set APP_DETECTOR_CHECKPOINT env var."
        )

    # 2. Split decider (LLM)
    split_decider = LlmSplitDecider(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        categories=categories,
    )

    # 3. Split category detector
    log.info("Using rule-based split category detector (detected - source)")
    split_cat_detector = RuleBasedSplitCategoryDetector()

    # 4. Draft generator (LLM)
    draft_generator = LlmDraftGenerator(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        categories=categories,
    )

    return AnalyzeAdUseCase(
        detector=detector,
        split_decider=split_decider,
        split_category_detector=split_cat_detector,
        draft_generator=draft_generator,
    )
