"""
Гибрид «энкодер + словарь»: блендинг вероятностей и признаки для стекера.

Применение (инференс) реализовано на чистом numpy по коэффициентам из artifacts.json —
sklearn нужен только на этапе обучения (ml/tune.py).
"""

import numpy as np

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# ── Детекция: пер-классовый бленд BERT-вероятности и словарных хитов ──────────

def detect_feature_matrix(p_bert: np.ndarray, hits: np.ndarray, unique: np.ndarray, c: int) -> np.ndarray:
    """Признаки класса c: [logit(p_bert), hits, unique]. Формы входов: [n, num_labels]."""
    return np.column_stack([logit(p_bert[:, c]), hits[:, c], unique[:, c]])


def blend_detect_probs(
    p_bert: np.ndarray,
    hits: np.ndarray,
    unique: np.ndarray,
    blend_coefs: list[dict],
) -> np.ndarray:
    """blend_coefs[c] = {"w": [w_logit, w_hits, w_unique], "b": bias}."""
    out = np.zeros_like(p_bert)
    for c, coef in enumerate(blend_coefs):
        x = detect_feature_matrix(p_bert, hits, unique, c)
        out[:, c] = sigmoid(x @ np.asarray(coef["w"]) + coef["b"])
    return out


# ── shouldSplit: стекер поверх модели, детекции и структурных признаков ──────

SPLIT_FEATURE_NAMES = [
    "split_logit",
    "n_detected",
    "max_detect_prob",
    "top3_detect_sum",
    "kw_hits_sum",
    "kw_unique_sum",
    "kw_categories",
    "kw_detailed_categories",  # категории, описанные >=2 разными фразами (признак «своего блока»)
]


def split_feature_matrix(
    split_probs: np.ndarray,
    detect_probs: np.ndarray,
    detect_thresholds: np.ndarray,
    hits: np.ndarray,
    unique: np.ndarray,
    markers: np.ndarray,
) -> np.ndarray:
    top3 = np.sort(detect_probs, axis=1)[:, -3:].sum(axis=1)
    base = np.column_stack(
        [
            logit(split_probs),
            (detect_probs >= detect_thresholds).sum(axis=1),
            detect_probs.max(axis=1),
            top3,
            hits.sum(axis=1),
            unique.sum(axis=1),
            (unique >= 1).sum(axis=1),
            (unique >= 2).sum(axis=1),
        ]
    )
    return np.column_stack([base, markers]).astype(np.float64)


def apply_split_stacker(features: np.ndarray, stacker: dict) -> np.ndarray:
    """stacker = {"mean": [...], "std": [...], "w": [...], "b": float}."""
    x = (features - np.asarray(stacker["mean"])) / np.asarray(stacker["std"])
    return sigmoid(x @ np.asarray(stacker["w"]) + stacker["b"])
