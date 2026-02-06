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
    max_grad_norm: float = 1.0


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

    device: str = "auto"  # "auto" | "cpu" | "mps"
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

    d_sae_multiplier: int = 4
    activation_fn: str = "relu"  # "relu" | "gelu"

    sparsity: SparsityConfig = field(default_factory=SparsityConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    interpret: InterpretConfig = field(default_factory=InterpretConfig)


def _deep_update(d: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k] = _deep_update(d[k], v)
        else:
            d[k] = v
    return d


def load_config(path: str) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    base = Config().__dict__.copy()
    base["sparsity"] = Config().sparsity.__dict__.copy()
    base["decoder"] = Config().decoder.__dict__.copy()
    base["optim"] = Config().optim.__dict__.copy()
    base["interpret"] = Config().interpret.__dict__.copy()

    merged = _deep_update(base, raw)

    cfg = Config(
        run_dir=merged["run_dir"],
        seed=int(merged["seed"]),
        device=merged["device"],
        llm_dtype=merged["llm_dtype"],
        sae_dtype=merged["sae_dtype"],
        model_name=merged["model_name"],
        layer_idx=int(merged["layer_idx"]),
        use_attention_mask=bool(merged["use_attention_mask"]),
        dataset_name=merged["dataset_name"],
        dataset_config=merged.get("dataset_config", ""),
        dataset_split=merged["dataset_split"],
        streaming=bool(merged["streaming"]),
        text_column=merged["text_column"],
        ctx_len=int(merged["ctx_len"]),
        batch_size=int(merged["batch_size"]),
        num_workers=int(merged["num_workers"]),
        train_steps=int(merged["train_steps"]),
        log_every=int(merged["log_every"]),
        save_every=int(merged["save_every"]),
        grad_accum_steps=int(merged["grad_accum_steps"]),
        d_sae_multiplier=int(merged["d_sae_multiplier"]),
        activation_fn=merged["activation_fn"],
        sparsity=SparsityConfig(**merged["sparsity"]),
        decoder=DecoderConfig(**merged["decoder"]),
        optim=OptimConfig(**merged["optim"]),
        interpret=InterpretConfig(**merged["interpret"]),
    )

    os.makedirs(cfg.run_dir, exist_ok=True)
    with open(os.path.join(cfg.run_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(merged, f, sort_keys=False)

    return cfg
