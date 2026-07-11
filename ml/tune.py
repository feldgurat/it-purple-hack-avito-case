"""
Тюнинг поверх OOF-предсказаний обученной модели:
1) пер-классовый бленд «BERT + словарь» для детекции + пороги по классам;
2) стекер для shouldSplit + порог;
3) экспорт artifacts.json для приложения и отчёт с метриками всех конфигураций.

Запуск (после ml.train):
    .venv/bin/python -m ml.tune --checkpoints app/checkpoints
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from ml.data import LABEL_MC_IDS, NUM_LABELS, label_matrix, load_markup, split_targets
from ml.keywords import KeyPhraseMatcher, load_phrases_csv
from ml.metrics import evaluate, tune_binary_threshold, tune_thresholds_per_class
from ml.stacking import (
    apply_split_stacker,
    blend_detect_probs,
    detect_feature_matrix,
    split_feature_matrix,
)


def crossval_probs(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray, **lr_kwargs) -> np.ndarray:
    """Кросс-валидационные вероятности логрега по тем же фолдам, что и OOF модели."""
    probs = np.zeros(len(y))
    for fold in np.unique(fold_ids):
        tr, va = fold_ids != fold, fold_ids == fold
        clf = LogisticRegression(max_iter=2000, **lr_kwargs).fit(X[tr], y[tr])
        probs[va] = clf.predict_proba(X[va])[:, 1]
    return probs


def keyword_features(samples, phrases_csv: str, cache_path: Path):
    if cache_path.exists():
        data = np.load(cache_path)
        if len(data["hits"]) == len(samples):
            return data["hits"], data["unique"], data["markers"]
    matcher = KeyPhraseMatcher(load_phrases_csv(phrases_csv), LABEL_MC_IDS)
    hits, unique, markers = [], [], []
    for s in samples:
        h, u = matcher.category_hits(s.description)
        hits.append(h)
        unique.append(u)
        markers.append(matcher.marker_features(s.description))
    hits, unique, markers = np.stack(hits), np.stack(unique), np.stack(markers)
    np.savez(cache_path, hits=hits, unique=unique, markers=markers)
    return hits, unique, markers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="case/rnc_dataset_markup.csv")
    parser.add_argument("--phrases", default="case/rnc_mic_key_phrases.csv")
    parser.add_argument("--checkpoints", default="app/checkpoints")
    args = parser.parse_args()

    ckpt = Path(args.checkpoints)
    samples = load_markup(args.data)
    y = label_matrix(samples)
    s = split_targets(samples)
    oof = np.load(ckpt / "oof.npz")
    p_bert, p_split, fold_ids = oof["detect"], oof["split"], oof["fold_ids"]
    assert len(p_bert) == len(samples), "oof.npz не соответствует датасету"

    print("Словарные признаки...", flush=True)
    hits, unique, markers = keyword_features(samples, args.phrases, ckpt / "kw_features.npz")

    # ── 1. Детекция ────────────────────────────────────────────────────────────
    # Бленд честно оцениваем кросс-валидацией по тем же фолдам.
    p_blend_cv = np.zeros_like(p_bert)
    blend_coefs = []
    for c in range(NUM_LABELS):
        X = detect_feature_matrix(p_bert, hits, unique, c)
        p_blend_cv[:, c] = crossval_probs(X, y[:, c], fold_ids)
        clf = LogisticRegression(max_iter=2000).fit(X, y[:, c])
        blend_coefs.append({"w": clf.coef_[0].tolist(), "b": float(clf.intercept_[0])})

    detect_th = tune_thresholds_per_class(y, p_blend_cv)
    detected_pred = (p_blend_cv >= detect_th).astype(np.float32)

    # ── 2. shouldSplit ─────────────────────────────────────────────────────────
    X_split = split_feature_matrix(p_split, p_blend_cv, detect_th, hits, unique, markers)
    mean, std = X_split.mean(axis=0), X_split.std(axis=0) + 1e-9
    Xn = (X_split - mean) / std
    p_split_cv = crossval_probs(Xn, s, fold_ids, C=0.5)
    split_th = tune_binary_threshold(s, p_split_cv)

    clf_split = LogisticRegression(max_iter=2000, C=0.5).fit(Xn, s)
    stacker = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "w": clf_split.coef_[0].tolist(),
        "b": float(clf_split.intercept_[0]),
    }

    # Пост-правило: сплит невозможен без найденных других категорий.
    has_detected = detected_pred.sum(axis=1) > 0
    split_pred = (p_split_cv >= split_th) & has_detected

    # ── 3. Отчёты ──────────────────────────────────────────────────────────────
    def show(name, y_pred, s_pred):
        rep = evaluate(y, s, y_pred, s_pred)
        print(f"\n--- {name} ---\n{rep}")
        return rep

    show("Словарь: unique>=1, split=false", (unique >= 1).astype(np.float32), np.zeros(len(s)))
    show("BERT @0.5", (p_bert >= 0.5).astype(np.float32), p_split >= 0.5)
    show(
        "BERT + пер-классовые пороги",
        (p_bert >= tune_thresholds_per_class(y, p_bert)).astype(np.float32),
        p_split >= tune_binary_threshold(s, p_split),
    )
    final = show("Гибрид (бленд + стекер + пороги)", detected_pred, split_pred)

    print("\nAccuracy shouldSplit по типам кейсов:")
    by_case = defaultdict(list)
    for i, smp in enumerate(samples):
        by_case[smp.case_type].append(split_pred[i] == bool(s[i]))
    for case, oks in sorted(by_case.items()):
        print(f"  {case:<50} {np.mean(oks):.4f} (n={len(oks)})")

    train_config = json.loads((ckpt / "train_config.json").read_text())
    artifacts = {
        **train_config,
        "detect_blend": blend_coefs,
        "detect_thresholds": detect_th.tolist(),
        "split_stacker": stacker,
        "split_threshold": split_th,
        "oof_metrics": {
            "detect_precision": final.detect_precision,
            "detect_recall": final.detect_recall,
            "detect_f1": final.detect_f1,
            "split_accuracy": final.split_accuracy,
            "split_f1": final.split_f1,
        },
    }
    (ckpt / "artifacts.json").write_text(json.dumps(artifacts, indent=2, ensure_ascii=False))
    print(f"\nСохранено: {ckpt / 'artifacts.json'}")


if __name__ == "__main__":
    main()
