from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict
import yaml
import os
from dataclasses import dataclass, field


@dataclass
class SparsityConfig:
    mode: str = "l1"         # "l1" | "topk"
    l1_lambda: float = 1e-3
    topk: int = 32


@dataclass
class DecoderConfig:
    unit_norm: bool = True


@dataclass
class OptimConfig:
    lr: float = 3e-4
    weight_decay: float = 0.0


@dataclass
class InterpretConfig:
    max_batches: int = 200
    features_to_track: int = 64
    topk_per_feature: int = 8
    window_tokens: int = 24


@dataclass
class Config:
    run_dir: str = "runs/latest"
    seed: int = 42

    device: str = "auto"
    llm_dtype: str = "float16"
    sae_dtype: str = "float32"

    model_name: str = "EleutherAI/pythia-70m-deduped"
    layer_idx: int = 4
    use_attention_mask: bool = True

    dataset_name: str = "wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    dataset_split: str = "train"
    streaming: bool = False
    text_column: str = "text"

    ctx_len: int = 128
    batch_size: int = 8
    num_workers: int = 0

    train_steps: int = 800
    log_every: int = 25
    save_every: int = 200
    grad_accum_steps: int = 1

    # antropic article
    d_sae_multiplier: int = 16
    activation_fn: str = "relu"

    sparsity: SparsityConfig = field(default_factory=SparsityConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    interpret: InterpretConfig = field(default_factory=InterpretConfig)


def load_config(path: str) -> Config:
    config = Config()

    os.makedirs(config.run_dir, exist_ok=True)
    with open(os.path.join(config.run_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    return config