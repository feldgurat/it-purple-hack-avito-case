"""
Лемматизированный матчер ключевых фраз словаря категорий + структурные признаки текста.

Используется и в обучении (признаки для стекера), и в инференсе приложения.
"""

import re
from functools import lru_cache

import numpy as np

TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")

# Маркеры «услуги предлагаются отдельно»
SEPARATE_MARKERS = [
    "отдельно",
    "частично",
    "по отдельности",
    "поэтапно",
    "выборочно",
    "отдельный вид работа",  # лемматизированная форма «отдельные виды работ»
    "любой этап",
]
# Маркеры «это состав комплексной услуги»
COMPLEX_MARKERS = [
    "под ключ",
    "все вид работа",  # «все виды работ»
    "весь спектр",
    "полный спектр",
    "полный цикл",
    "комплексный",
    "комплекс работа",
    "многое другой",  # «и многое другое»
    "и т д",
    "любой сложность",
]

BULLET_RE = re.compile(r"^\s*[-–—•*✔✅◦▪·]|^\s*\d+[.)]\s", re.MULTILINE)
# «Блоки» внутри строки: «...проводка. -сантехник. установка...»
INLINE_BLOCK_RE = re.compile(r"[.!?;]\s*[-–—•]")


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3

    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=200_000)
def _lemma(token: str) -> str:
    return _morph().parse(token)[0].normal_form


def lemmatize(text: str) -> list[str]:
    return [_lemma(t) for t in TOKEN_RE.findall(text.lower())]


class KeyPhraseMatcher:
    """Ищет фразы словаря в тексте по последовательностям лемм."""

    def __init__(self, phrases_by_mc: dict[int, list[str]], label_mc_ids: list[int]):
        self._label_mc_ids = label_mc_ids
        # mc_id -> список фраз, каждая — кортеж лемм
        self._phrase_lemmas: dict[int, list[tuple[str, ...]]] = {
            mc_id: sorted(
                {tuple(lemmatize(p)) for p in phrases if p.strip()},
                key=len,
                reverse=True,
            )
            for mc_id, phrases in phrases_by_mc.items()
        }
        self._separate = [tuple(m.split()) for m in SEPARATE_MARKERS]
        self._complex = [tuple(m.split()) for m in COMPLEX_MARKERS]

    @staticmethod
    def _count_seq(lemmas: list[str], phrase: tuple[str, ...]) -> int:
        if len(phrase) == 1:
            return lemmas.count(phrase[0])
        n, k, count = len(lemmas), len(phrase), 0
        for i in range(n - k + 1):
            if tuple(lemmas[i : i + k]) == phrase:
                count += 1
        return count

    def category_hits(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """Возвращает (hits, unique) — векторы длины len(label_mc_ids):
        сколько всего вхождений фраз категории и сколько разных фраз найдено."""
        lemmas = lemmatize(text)
        hits = np.zeros(len(self._label_mc_ids), dtype=np.float32)
        unique = np.zeros(len(self._label_mc_ids), dtype=np.float32)
        for i, mc_id in enumerate(self._label_mc_ids):
            for phrase in self._phrase_lemmas.get(mc_id, []):
                c = self._count_seq(lemmas, phrase)
                if c:
                    hits[i] += c
                    unique[i] += 1
        return hits, unique

    def marker_features(self, text: str) -> np.ndarray:
        """Структурные признаки для решения о сплите."""
        lemmas = lemmatize(text)
        sep = float(sum(self._count_seq(lemmas, m) for m in self._separate))
        comp = float(sum(self._count_seq(lemmas, m) for m in self._complex))
        lines = [ln for ln in text.splitlines() if ln.strip()]
        n_lines = len(lines)
        n_bullets = len(BULLET_RE.findall(text))
        n_inline_blocks = len(INLINE_BLOCK_RE.findall(text))
        n_headers = sum(1 for ln in lines if ln.strip().endswith(":") and len(ln.strip()) < 60)
        return np.array(
            [
                sep,
                comp,
                float(n_lines),
                float(n_bullets),
                float(n_inline_blocks),
                float(n_headers),
                float(len(text)) / 1000.0,
                float(n_bullets + n_inline_blocks) / max(n_lines, 1),
            ],
            dtype=np.float32,
        )

    MARKER_FEATURE_NAMES = [
        "sep_markers",
        "complex_markers",
        "n_lines",
        "n_bullets",
        "n_inline_blocks",
        "n_headers",
        "text_len_k",
        "bullet_ratio",
    ]


def load_phrases_csv(path: str) -> dict[int, list[str]]:
    import csv

    phrases: dict[int, list[str]] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            phrases[int(row["mcId"])] = [p.strip() for p in row["keyPhrases"].split(";") if p.strip()]
    return phrases
