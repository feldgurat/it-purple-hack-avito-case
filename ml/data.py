"""
Загрузка и подготовка разметки rnc_dataset_markup.csv.

Единственный реальный (не синтетический) размеченный датасет кейса:
2480 объявлений, все из исходной категории 101, метки — 10 категорий 102..111.
Инвариант данных: при shouldSplit=true targetSplitMcIds == targetDetectedMcIds.
"""

import ast
import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

# Целевые метки — все категории, кроме исходной 101 (она не встречается в разметке
# и по условию кейса не учитывается в метриках).
LABEL_MC_IDS = [102, 103, 104, 105, 106, 107, 108, 109, 110, 111]
LABEL_INDEX = {mc_id: i for i, mc_id in enumerate(LABEL_MC_IDS)}
NUM_LABELS = len(LABEL_MC_IDS)

RANDOM_SEED = 42


@dataclass
class Sample:
    item_id: int
    source_mc_id: int
    source_mc_title: str
    description: str
    detected_mc_ids: list[int]
    should_split: bool
    case_type: str

    @property
    def label_vector(self) -> np.ndarray:
        y = np.zeros(NUM_LABELS, dtype=np.float32)
        for mc_id in self.detected_mc_ids:
            if mc_id in LABEL_INDEX:
                y[LABEL_INDEX[mc_id]] = 1.0
        return y


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load_markup(path: str | Path) -> list[Sample]:
    """Читает разметку, убирает дубликаты текстов (при конфликте меток — первый)."""
    samples: list[Sample] = []
    seen: set[str] = set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter=";")):
            key = hashlib.md5(_normalize_for_dedup(row["description"]).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            # В исходных данных есть запись с потерянным itemId
            # (на его месте стоит caseType) — остальные поля валидны.
            try:
                item_id = int(row["itemId"])
            except ValueError:
                item_id = -(i + 1)
            samples.append(
                Sample(
                    item_id=item_id,
                    source_mc_id=int(row["sourceMcId"]),
                    source_mc_title=row["sourceMcTitle"],
                    description=row["description"],
                    detected_mc_ids=sorted(ast.literal_eval(row["targetDetectedMcIds"])),
                    should_split=row["shouldSplit"] == "True",
                    case_type=row["caseType"],
                )
            )
    return samples


def make_folds(samples: list[Sample], n_folds: int = 5) -> np.ndarray:
    """Возвращает массив fold_id для каждого сэмпла.

    Стратификация по caseType: он кодирует и shouldSplit, и наличие
    других категорий, так что все три типа распределяются равномерно.
    """
    strata = [s.case_type for s in samples]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    fold_ids = np.zeros(len(samples), dtype=np.int64)
    for fold, (_, val_idx) in enumerate(skf.split(np.zeros(len(samples)), strata)):
        fold_ids[val_idx] = fold
    return fold_ids


def label_matrix(samples: list[Sample]) -> np.ndarray:
    return np.stack([s.label_vector for s in samples])


def split_targets(samples: list[Sample]) -> np.ndarray:
    return np.array([s.should_split for s in samples], dtype=np.float32)
