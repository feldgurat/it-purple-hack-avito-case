"""
Соревновательные метрики кейса.

- micro Precision / Recall / F1 по дополнительным микрокатегориям
  (исходная категория объявления в расчёт не входит);
- accuracy по shouldSplit;
- micro F1 по split-множествам (детекция ∧ решение о сплите вместе).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class EvalReport:
    detect_precision: float
    detect_recall: float
    detect_f1: float
    split_accuracy: float
    split_f1: float

    def __str__(self) -> str:
        return (
            f"detected  micro P={self.detect_precision:.4f} R={self.detect_recall:.4f} "
            f"F1={self.detect_f1:.4f}\n"
            f"shouldSplit accuracy={self.split_accuracy:.4f}\n"
            f"splitMcIds micro F1={self.split_f1:.4f}"
        )


def micro_prf(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """y_true, y_pred — бинарные матрицы [n_samples, n_labels]."""
    tp = float((y_true * y_pred).sum())
    pred_pos = float(y_pred.sum())
    true_pos = float(y_true.sum())
    precision = tp / pred_pos if pred_pos else 0.0
    recall = tp / true_pos if true_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate(
    y_true: np.ndarray,
    split_true: np.ndarray,
    y_pred: np.ndarray,
    split_pred: np.ndarray,
) -> EvalReport:
    """
    y_*: бинарные матрицы detected [n, num_labels] (исходная категория уже исключена);
    split_*: бинарные векторы shouldSplit [n].

    split-множество = detected при shouldSplit else пустое
    (инвариант разметки: targetSplitMcIds == targetDetectedMcIds при сплите).
    """
    p, r, f1 = micro_prf(y_true, y_pred)
    acc = float((split_true.astype(bool) == split_pred.astype(bool)).mean())

    split_set_true = y_true * split_true.reshape(-1, 1)
    split_set_pred = y_pred * split_pred.reshape(-1, 1)
    _, _, split_f1 = micro_prf(split_set_true, split_set_pred)

    return EvalReport(p, r, f1, acc, split_f1)


def tune_thresholds_per_class(
    y_true: np.ndarray,
    probs: np.ndarray,
    grid: np.ndarray | None = None,
    passes: int = 2,
) -> np.ndarray:
    """Покоординатный подбор порогов по классам под общий micro-F1."""
    if grid is None:
        grid = np.arange(0.05, 0.96, 0.01)
    n_labels = y_true.shape[1]
    thresholds = np.full(n_labels, 0.5)

    def f1_with(th: np.ndarray) -> float:
        return micro_prf(y_true, (probs >= th).astype(np.float32))[2]

    best = f1_with(thresholds)
    for _ in range(passes):
        for c in range(n_labels):
            saved = thresholds[c]
            for t in grid:
                thresholds[c] = t
                score = f1_with(thresholds)
                if score > best:
                    best = score
                    saved = t
            thresholds[c] = saved
    return thresholds


def tune_binary_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Порог бинарного классификатора под accuracy."""
    best_t, best_acc = 0.5, 0.0
    for t in np.arange(0.05, 0.96, 0.01):
        acc = float((y_true.astype(bool) == (probs >= t)).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_t
