"""
Application layer: use cases (orchestration).
"""

import time
from dataclasses import dataclass

from core.domain import (
    AdListing,
    AnalysisResult,
    ICategoryDetector,
    ISplitDecider,
    ISplitCategoryDetector,
    IDraftGenerator,
)


@dataclass
class AnalysisResponse:
    result: AnalysisResult
    elapsed_seconds: float


class AnalyzeAdUseCase:
    """
    Основной сценарий: анализ объявления.

    Оркестрирует детекцию категорий, решение о сплите,
    определение категорий для сплита и генерацию черновиков.
    """

    def __init__(
        self,
        detector: ICategoryDetector,
        split_decider: ISplitDecider,
        split_category_detector: ISplitCategoryDetector,
        draft_generator: IDraftGenerator,
    ):
        self._detector = detector
        self._split_decider = split_decider
        self._split_category_detector = split_category_detector
        self._draft_generator = draft_generator

    def execute(self, ad: AdListing) -> AnalysisResponse:
        start = time.perf_counter()

        # 1. Определить микрокатегории в тексте
        detected_mc_ids = self._detector.detect(ad)

        # 2. Решить, нужно ли делить
        should_split, confidence = self._split_decider.should_split(ad, detected_mc_ids)

        # 3. Если нужно делить — определить для каких категорий
        split_mc_ids = []
        drafts = []

        if should_split and detected_mc_ids:
            split_mc_ids = self._split_category_detector.detect_split_categories(
                ad, detected_mc_ids
            )

            # 4. Сгенерировать черновики
            if split_mc_ids:
                drafts = self._draft_generator.generate(ad, split_mc_ids)

        elapsed = time.perf_counter() - start

        return AnalysisResponse(
            result=AnalysisResult(
                detected_mc_ids=detected_mc_ids,
                should_split=should_split,
                split_mc_ids=split_mc_ids,
                drafts=drafts,
                confidence=confidence,
            ),
            elapsed_seconds=round(elapsed, 3),
        )
