"""
Двухголовая модель: общий энкодер + multi-label детекция категорий + бинарный shouldSplit.

Один forward даёт оба предсказания — LLM и отдельная модель сплита не нужны.
"""

import torch
import torch.nn as nn
from transformers import AutoModel


def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


class TwoHeadEncoder(nn.Module):
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.detect_head = nn.Linear(hidden, num_labels)
        self.split_head = nn.Linear(hidden, 1)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(mean_pool(out.last_hidden_state, attention_mask))
        return self.detect_head(pooled), self.split_head(pooled).squeeze(-1)


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def encode_texts(tokenizer, texts: list[str], max_len: int):
    """Токенизация с обрезкой «начало+конец» для длинных текстов:
    в конце объявления часто стоит решающее «...а также делаем отдельно»."""
    head = int(max_len * 0.7)
    tail = max_len - head
    enc = tokenizer(texts, truncation=False, add_special_tokens=True)
    input_ids, attention_mask = [], []
    pad_id = tokenizer.pad_token_id
    for ids in enc["input_ids"]:
        if len(ids) > max_len:
            ids = ids[:head] + ids[-tail:]
        input_ids.append(ids)
    # Паддинг до кратной 64 длины: меньше уникальных форм тензоров —
    # меньше фрагментация аллокатора MPS.
    longest = max(len(ids) for ids in input_ids)
    longest = min(((longest + 63) // 64) * 64, max_len)
    for i, ids in enumerate(input_ids):
        pad = longest - len(ids)
        attention_mask.append([1] * len(ids) + [0] * pad)
        input_ids[i] = ids + [pad_id] * pad
    return torch.tensor(input_ids), torch.tensor(attention_mask)
