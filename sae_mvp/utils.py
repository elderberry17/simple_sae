from __future__ import annotations
import os
import json
import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # no cuda seeds needed; but keep deterministic-ish
    torch.use_deterministic_algorithms(False)


def save_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def format_tokens_snippet(tokenizer, input_ids, center_idx: int, window: int) -> str:
    # input_ids: 1D list/np/torch of token ids
    n = len(input_ids)
    lo = max(0, center_idx - window)
    hi = min(n, center_idx + window + 1)
    snippet_ids = input_ids[lo:hi]
    text = tokenizer.decode(snippet_ids, skip_special_tokens=True)
    return text.replace("\n", " ").strip()
