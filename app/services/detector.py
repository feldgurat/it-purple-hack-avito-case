"""
Infrastructure: BERT multi-label classifier для детекции микрокатегорий.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

from core.domain import ICategoryDetector, AdListing
from services.catalog import MC_IDS, MC_INDEX, NUM_LABELS


class _BERTMultiLabel(nn.Module):
    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden, num_labels),
        )

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        return self.classifier(cls)


class BertCategoryDetector(ICategoryDetector):
    """Определяет detectedMcIds через BERT multi-label."""

    def __init__(
        self,
        checkpoint_path: str,
        model_name: str,
        max_len: int = 512,
        threshold: float = 0.5,
    ):
        self._max_len = max_len
        self._threshold = threshold
        self._device = self._resolve_device()

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)

        checkpoint = torch.load(checkpoint_path, map_location=self._device, weights_only=True)
        self._threshold = checkpoint.get("threshold", threshold)

        self._model = _BERTMultiLabel(model_name, NUM_LABELS).to(self._device)
        self._model.load_state_dict(checkpoint["model_state"])
        self._model.eval()

    def detect(self, ad: AdListing) -> list[int]:
        encoding = self._tokenizer(
            ad.description,
            max_length=self._max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self._model(
                encoding["input_ids"].to(self._device),
                encoding["attention_mask"].to(self._device),
            )
            probs = torch.sigmoid(logits).cpu().squeeze()

        found = []
        for i, mc_id in enumerate(MC_IDS):
            if probs[i].item() >= self._threshold:
                found.append(mc_id)
        return sorted(found)

    @staticmethod
    def _resolve_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
