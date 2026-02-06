from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from .device import resolve_dtype


@dataclass
class LLMBundle:
    tokenizer: any
    model: torch.nn.Module
    d_model: int


def load_llm(model_name: str, llm_dtype: str, device: torch.device) -> LLMBundle:
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        # make batching easier
        tokenizer.pad_token = tokenizer.eos_token

    dtype = resolve_dtype(llm_dtype)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model.to(device)
    model.eval()

    # infer d_model robustly
    d_model = None
    cfg = getattr(model, "config", None)
    for attr in ("hidden_size", "n_embd", "d_model"):
        if cfg is not None and hasattr(cfg, attr):
            d_model = int(getattr(cfg, attr))
            break
    if d_model is None:
        # fallback: try embeddings weight
        d_model = model.get_input_embeddings().weight.shape[1]

    return LLMBundle(tokenizer=tokenizer, model=model, d_model=d_model)


@torch.no_grad()
def get_hidden_states(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    layer_idx: int,
) -> torch.Tensor:
    """
    Returns hidden states at layer_idx: shape [B, T, d_model]
    In HF, hidden_states[0] is embeddings, then per layer.
    """
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    hs = out.hidden_states[layer_idx]  # [B, T, d_model]
    return hs
