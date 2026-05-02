"""
Infrastructure: определение категорий для сплита.

Две реализации:
- RuleBasedSplitCategoryDetector: detected - source (простая эвристика)
- BertSplitCategoryDetector: BERT multi-label на targetSplitMcIds
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

from core.domain import ISplitCategoryDetector, AdListing
from services.catalog import MC_IDS, MC_INDEX, NUM_LABELS


class RuleBasedSplitCategoryDetector(ISplitCategoryDetector):
    """Простая эвристика: все detected кроме исходной категории."""

    def detect_split_categories(self, ad: AdListing, detected_mc_ids: list[int]) -> list[int]:
        return sorted(mid for mid in detected_mc_ids if mid != ad.source_mc_id)
