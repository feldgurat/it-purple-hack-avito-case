"""
K-fold обучение двухголовой модели (детекция категорий + shouldSplit).

Запуск из корня репозитория:
    .venv/bin/python -m ml.train --backbone cointegrated/rubert-tiny2 --out-dir app/checkpoints

Артефакты в out-dir:
    fold{K}.pt        — веса модели (fp16)
    oof.npz           — out-of-fold вероятности (detect_probs, split_probs, fold_ids)
    train_config.json — бэкбон, max_len, метки
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from ml.data import LABEL_MC_IDS, NUM_LABELS, RANDOM_SEED, label_matrix, load_markup, make_folds, split_targets
from ml.metrics import evaluate
from ml.model import TwoHeadEncoder, encode_texts, resolve_device


def batches(indices: np.ndarray, texts: list[str], batch_size: int, shuffle: bool, seed: int):
    """Нарезка на батчи с группировкой по длине текста.

    Батч из текстов близкой длины паддится коротко — на MPS это ускоряет
    эпоху в разы. При shuffle длины сортируются с шумом, порядок батчей
    случайный (аналог group_by_length в transformers).
    """
    lengths = np.array([len(texts[i]) for i in indices], dtype=np.float64)
    if shuffle:
        rng = np.random.default_rng(seed)
        lengths = lengths * rng.uniform(0.8, 1.25, size=len(lengths))
    idx = indices[np.argsort(lengths)]
    batch_list = [idx[s : s + batch_size] for s in range(0, len(idx), batch_size)]
    if shuffle:
        rng.shuffle(batch_list)
    yield from batch_list


@torch.no_grad()
def predict(model, tokenizer, texts, indices, device, max_len, batch_size):
    model.eval()
    detect = np.zeros((len(indices), NUM_LABELS), dtype=np.float32)
    split = np.zeros(len(indices), dtype=np.float32)
    pos = {int(g): i for i, g in enumerate(indices)}
    for batch_idx in batches(indices, texts, batch_size, shuffle=False, seed=0):
        ids, mask = encode_texts(tokenizer, [texts[i] for i in batch_idx], max_len)
        d_logits, s_logits = model(ids.to(device), mask.to(device))
        rows = [pos[int(i)] for i in batch_idx]
        detect[rows] = torch.sigmoid(d_logits).float().cpu().numpy()
        split[rows] = torch.sigmoid(s_logits).float().cpu().numpy()
    return detect, split


def train_fold(fold, samples, fold_ids, texts, y, s, args, device, out_dir):
    torch.manual_seed(RANDOM_SEED + fold)
    train_idx = np.where(fold_ids != fold)[0]
    val_idx = np.where(fold_ids == fold)[0]

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    model = TwoHeadEncoder(args.backbone, NUM_LABELS).to(device)

    pos_weight = torch.tensor((1 - s[train_idx].mean()) / max(s[train_idx].mean(), 1e-6)).to(device)
    detect_loss_fn = nn.BCEWithLogitsLoss()
    split_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = (len(train_idx) + args.batch_size - 1) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    y_t = torch.tensor(y)
    s_t = torch.tensor(s)
    best_score, best_state = -1.0, None

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        for step, batch_idx in enumerate(
            batches(train_idx, texts, args.batch_size, shuffle=True, seed=RANDOM_SEED * 100 + fold * 10 + epoch)
        ):
            ids, mask = encode_texts(tokenizer, [texts[i] for i in batch_idx], args.max_len)
            d_logits, s_logits = model(ids.to(device), mask.to(device))
            rows = torch.tensor(batch_idx)
            loss = detect_loss_fn(d_logits, y_t[rows].to(device)) + args.split_loss_weight * split_loss_fn(
                s_logits, s_t[rows].to(device)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += float(loss.detach())
            if device.type == "mps" and step % 32 == 31:
                torch.mps.empty_cache()
            if step % 25 == 24:
                print(
                    f"[fold {fold}] epoch {epoch + 1} step {step + 1}/{steps_per_epoch} "
                    f"loss={total_loss / (step + 1):.4f}",
                    flush=True,
                )

        if device.type == "mps":
            torch.mps.empty_cache()
        d_probs, s_probs = predict(model, tokenizer, texts, val_idx, device, args.max_len, args.batch_size * 2)
        report = evaluate(y[val_idx], s[val_idx], (d_probs >= 0.5).astype(np.float32), s_probs >= 0.5)
        score = (report.detect_f1 + report.split_accuracy) / 2
        print(
            f"[fold {fold}] epoch {epoch + 1}/{args.epochs} "
            f"loss={total_loss / steps_per_epoch:.4f} "
            f"val detect F1={report.detect_f1:.4f} split acc={report.split_accuracy:.4f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.float() for k, v in best_state.items()})
    model.to(device)
    torch.save(best_state, out_dir / f"fold{fold}.pt")
    return predict(model, tokenizer, texts, val_idx, device, args.max_len, args.batch_size * 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="case/rnc_dataset_markup.csv")
    parser.add_argument("--backbone", default="cointegrated/rubert-tiny2")
    parser.add_argument("--out-dir", default="app/checkpoints")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    # 1e-4 подобран под rubert-tiny2; для больших бэкбонов ставьте 2e-5..3e-5
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--split-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="cpu надёжнее на машинах с 8 ГБ RAM (MPS делит память с системой)",
    )
    args = parser.parse_args()

    samples = load_markup(args.data)
    fold_ids = make_folds(samples, args.folds)
    texts = [s.description for s in samples]
    y = label_matrix(samples)
    s = split_targets(samples)
    device = resolve_device() if args.device == "auto" else torch.device(args.device)
    torch.set_num_threads(max(torch.get_num_threads(), 4))
    print(f"samples={len(samples)} device={device} backbone={args.backbone}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    oof_detect = np.zeros((len(samples), NUM_LABELS), dtype=np.float32)
    oof_split = np.zeros(len(samples), dtype=np.float32)
    for fold in range(args.folds):
        d_probs, s_probs = train_fold(fold, samples, fold_ids, texts, y, s, args, device, out_dir)
        val_idx = np.where(fold_ids == fold)[0]
        oof_detect[val_idx] = d_probs
        oof_split[val_idx] = s_probs

    np.savez(out_dir / "oof.npz", detect=oof_detect, split=oof_split, fold_ids=fold_ids)
    (out_dir / "train_config.json").write_text(
        json.dumps(
            {
                "backbone": args.backbone,
                "max_len": args.max_len,
                "label_mc_ids": LABEL_MC_IDS,
                "folds": args.folds,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
            },
            indent=2,
        )
    )

    report = evaluate(y, s, (oof_detect >= 0.5).astype(np.float32), oof_split >= 0.5)
    print("\n=== OOF (пороги 0.5, без тюнинга) ===")
    print(report)


if __name__ == "__main__":
    main()
