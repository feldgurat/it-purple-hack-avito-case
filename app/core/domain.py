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


@dataclass(frozen=True)
class Draft:
    mc_id: int
    mc_title: str
    text: str


@dataclass
class AnalysisResult:
    detected_mc_ids: list[int]
    should_split: bool
    split_mc_ids: list[int]
    drafts: list[Draft]
    confidence: float | None = None


# ── Ports (abstract interfaces) ────────────────────────────────────────────────

class ICategoryDetector(ABC):
    """Определяет какие микрокатегории присутствуют в тексте."""

    @abstractmethod
    def detect(self, ad: AdListing) -> list[int]:
        ...


class ISplitDecider(ABC):
    """Решает, нужно ли создавать отдельные черновики."""

    @abstractmethod
    def should_split(self, ad: AdListing, detected_mc_ids: list[int]) -> tuple[bool, float | None]:
        """Возвращает (решение, confidence)."""
        ...


class ISplitCategoryDetector(ABC):
    """Определяет для каких микрокатегорий создавать черновики."""

    @abstractmethod
    def detect_split_categories(self, ad: AdListing, detected_mc_ids: list[int]) -> list[int]:
        ...


class IDraftGenerator(ABC):
    """Генерирует тексты черновиков для выбранных микрокатегорий."""

    @abstractmethod
    def generate(self, ad: AdListing, mc_ids: list[int]) -> list[Draft]:
        ...
