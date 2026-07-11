"""
Application layer: use cases (orchestration).
"""

import time
from dataclasses import dataclass

from core.domain import AdListing, AnalysisResult, IAdAnalyzer, IDraftGenerator


@dataclass
class AnalysisResponse:
    result: AnalysisResult
    elapsed_seconds: float


class AnalyzeAdUseCase:
    """Анализ объявления: предсказание категорий/сплита + генерация черновиков."""

    def __init__(self, analyzer: IAdAnalyzer, draft_generator: IDraftGenerator):
        self._analyzer = analyzer
        self._draft_generator = draft_generator

    def execute(self, ad: AdListing) -> AnalysisResponse:
        start = time.perf_counter()

        prediction = self._analyzer.analyze(ad)

        drafts = []
        if prediction.should_split and prediction.split_mc_ids:
            drafts = self._draft_generator.generate(ad, prediction.split_mc_ids)

        return AnalysisResponse(
            result=AnalysisResult(
                detected_mc_ids=prediction.detected_mc_ids,
                should_split=prediction.should_split,
                split_mc_ids=prediction.split_mc_ids,
                drafts=drafts,
                confidence=prediction.confidence,
            ),
            elapsed_seconds=round(time.perf_counter() - start, 3),
        )
