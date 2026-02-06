from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Dict, Any, Optional, List
import torch
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset


@dataclass
class Batch:
    input_ids: torch.Tensor        # [B, T]
    attention_mask: Optional[torch.Tensor]  # [B, T] or None


class TokenStreamDataset(IterableDataset):
    """
    Streams raw text -> tokenizes -> yields fixed-length chunks.
    Works with datasets streaming or non-streaming.
    """
    def __init__(
        self,
        dataset_name: str,
        dataset_config: str,
        split: str,
        streaming: bool,
        text_column: str,
        tokenizer,
        ctx_len: int,
        shuffle_buffer: int = 10_000,
    ):
        super().__init__()
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split
        self.streaming = streaming
        self.text_column = text_column
        self.tokenizer = tokenizer
        self.ctx_len = ctx_len
        self.shuffle_buffer = shuffle_buffer

        if self.dataset_config:
            ds = load_dataset(self.dataset_name, self.dataset_config, split=self.split, streaming=self.streaming)
        else:
            ds = load_dataset(self.dataset_name, split=self.split, streaming=self.streaming)

        # simple shuffle for streaming
        if self.streaming:
            ds = ds.shuffle(buffer_size=self.shuffle_buffer, seed=42)

        self.ds = ds

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        buffer: List[int] = []
        for ex in self.ds:
            text = ex.get(self.text_column, "")
            if not isinstance(text, str) or not text.strip():
                continue
            toks = self.tokenizer(
                text,
                add_special_tokens=False,
                return_attention_mask=False,
                return_tensors=None,
            )["input_ids"]

            if not toks:
                continue
            buffer.extend(toks)

            while len(buffer) >= self.ctx_len:
                chunk = buffer[:self.ctx_len]
                buffer = buffer[self.ctx_len:]
                yield {"input_ids": chunk}


def collate_tokens(batch: List[Dict[str, Any]], pad_id: int, ctx_len: int, use_attention_mask: bool) -> Batch:
    # All items are fixed length already (ctx_len), but keep robust:
    bsz = len(batch)
    ids = torch.full((bsz, ctx_len), pad_id, dtype=torch.long)
    for i, ex in enumerate(batch):
        seq = ex["input_ids"][:ctx_len]
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
    attn = None
    if use_attention_mask:
        attn = (ids != pad_id).to(torch.long)
    return Batch(input_ids=ids, attention_mask=attn)


def build_dataloader(
    tokenizer,
    dataset_name: str,
    dataset_config: str,
    split: str,
    streaming: bool,
    text_column: str,
    ctx_len: int,
    batch_size: int,
    num_workers: int,
    use_attention_mask: bool,
) -> DataLoader:
    ds = TokenStreamDataset(
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        split=split,
        streaming=streaming,
        text_column=text_column,
        tokenizer=tokenizer,
        ctx_len=ctx_len,
    )
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        # for GPT-like tokenizers, pad can be unset; use eos as pad
        pad_id = tokenizer.eos_token_id

    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=lambda b: collate_tokens(b, pad_id=pad_id, ctx_len=ctx_len, use_attention_mask=use_attention_mask),
        pin_memory=False,
    )
