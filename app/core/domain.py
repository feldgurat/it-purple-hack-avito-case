"""
Domain layer: entities, value objects, abstract interfaces (ports).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


# ── Entities ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class MicroCategory:
    mc_id: int
    title: str
    key_phrases: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AdListing:
    source_mc_id: int
    source_mc_title: str
    title: str
    description: str

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.description}".strip()


@dataclass(frozen=True)
class Draft:
    mc_id: int
    mc_title: str
    text: str


@dataclass(frozen=True)
class AdPrediction:
    """Результат анализа: категории + решение о сплите (одна модель, один проход)."""

    detected_mc_ids: list[int]
    should_split: bool
    split_mc_ids: list[int]
    confidence: float


@dataclass
class AnalysisResult:
    detected_mc_ids: list[int]
    should_split: bool
    split_mc_ids: list[int]
    drafts: list[Draft]
    confidence: float | None = None


# ── Ports (abstract interfaces) ────────────────────────────────────────────────

class IAdAnalyzer(ABC):
    """Определяет категории в тексте и необходимость сплита."""

    @abstractmethod
    def analyze(self, ad: AdListing) -> AdPrediction:
        ...


class IDraftGenerator(ABC):
    """Генерирует тексты черновиков для выбранных микрокатегорий."""

    @abstractmethod
    def generate(self, ad: AdListing, mc_ids: list[int]) -> list[Draft]:
        ...
