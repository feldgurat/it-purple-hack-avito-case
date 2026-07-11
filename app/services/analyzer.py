"""
Infrastructure: гибридный анализатор.

Ансамбль K-fold чекпоинтов двухголового энкодера + словарный матчер + стекер:
- detected: пер-классовый бленд «вероятность энкодера + хиты словаря», пороги по классам;
- shouldSplit: логистический стекер поверх вероятности модели, детекции и
  структурных признаков текста.

Все коэффициенты и пороги — из artifacts.json (ml/tune.py). LLM не используется.
"""

import json
import logging
from pathlib import Path

import numpy as np
import torch

from core.domain import AdListing, AdPrediction, IAdAnalyzer, MicroCategory
from ml.keywords import KeyPhraseMatcher
from ml.model import TwoHeadEncoder, encode_texts, resolve_device
from ml.stacking import apply_split_stacker, blend_detect_probs, split_feature_matrix

log = logging.getLogger(__name__)


class HybridAnalyzer(IAdAnalyzer):
    def __init__(self, checkpoints_dir: str, categories: dict[int, MicroCategory]):
        ckpt = Path(checkpoints_dir)
        artifacts_path = ckpt / "artifacts.json"
        if not artifacts_path.exists():
            raise FileNotFoundError(
                f"{artifacts_path} не найден. Обучите модель: "
                "python -m ml.train && python -m ml.tune"
            )
        self._art = json.loads(artifacts_path.read_text())
        self._label_mc_ids: list[int] = self._art["label_mc_ids"]
        self._max_len: int = self._art["max_len"]
        self._detect_thresholds = np.asarray(self._art["detect_thresholds"])
        self._device = resolve_device()

        from transformers import AutoTokenizer

        backbone = self._art["backbone"]
        self._tokenizer = AutoTokenizer.from_pretrained(backbone)
        self._models = []
        for path in sorted(ckpt.glob("fold*.pt")):
            model = TwoHeadEncoder(backbone, len(self._label_mc_ids))
            state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict({k: v.float() for k, v in state.items()})
            model.to(self._device).eval()
            self._models.append(model)
        if not self._models:
            raise FileNotFoundError(f"В {ckpt} нет чекпоинтов fold*.pt")
        log.info(
            f"HybridAnalyzer: {backbone}, ансамбль из {len(self._models)} фолдов, "
            f"device={self._device}"
        )

        self._matcher = KeyPhraseMatcher(
            {mc.mc_id: mc.key_phrases for mc in categories.values()},
            self._label_mc_ids,
        )

    @torch.no_grad()
    def _encoder_probs(self, text: str) -> tuple[np.ndarray, float]:
        ids, mask = encode_texts(self._tokenizer, [text], self._max_len)
        ids, mask = ids.to(self._device), mask.to(self._device)
        detect_sum, split_sum = None, 0.0
        for model in self._models:
            d_logits, s_logits = model(ids, mask)
            d = torch.sigmoid(d_logits)[0].cpu().numpy()
            detect_sum = d if detect_sum is None else detect_sum + d
            split_sum += float(torch.sigmoid(s_logits)[0])
        n = len(self._models)
        return detect_sum / n, split_sum / n

    def analyze(self, ad: AdListing) -> AdPrediction:
        text = ad.full_text

        p_detect, p_split = self._encoder_probs(text)
        hits, unique = self._matcher.category_hits(text)
        markers = self._matcher.marker_features(text)

        p_blend = blend_detect_probs(
            p_detect[None], hits[None], unique[None], self._art["detect_blend"]
        )[0]
        detected = [
            mc_id
            for i, mc_id in enumerate(self._label_mc_ids)
            if p_blend[i] >= self._detect_thresholds[i]
        ]

        features = split_feature_matrix(
            np.array([p_split]),
            p_blend[None],
            self._detect_thresholds,
            hits[None],
            unique[None],
            markers[None],
        )
        split_prob = float(apply_split_stacker(features, self._art["split_stacker"])[0])

        split_mc_ids = sorted(m for m in detected if m != ad.source_mc_id)
        should_split = split_prob >= self._art["split_threshold"] and bool(split_mc_ids)

        return AdPrediction(
            detected_mc_ids=sorted(detected),
            should_split=should_split,
            split_mc_ids=split_mc_ids if should_split else [],
            confidence=round(split_prob, 4),
        )
