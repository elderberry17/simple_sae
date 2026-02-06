from __future__ import annotations

import os
import time
import argparse
from tqdm import tqdm
import torch

from .config import load_config
from .device import resolve_device, resolve_dtype
from .utils import set_seed, save_json
from .llm import load_llm, get_hidden_states
from .data import build_dataloader
from .sae import SparseAutoencoder, sae_loss


def _save_checkpoint(path: str, sae: torch.nn.Module, optim: torch.optim.Optimizer, step: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "step": step,
            "sae_state": sae.state_dict(),
            "optim_state": optim.state_dict(),
        },
        path,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    device = resolve_device(cfg.device)
    sae_dtype = resolve_dtype(cfg.sae_dtype)

    bundle = load_llm(cfg.model_name, cfg.llm_dtype, device)
    tokenizer, model, d_model = bundle.tokenizer, bundle.model, bundle.d_model

    d_sae = cfg.d_sae_multiplier * d_model

    sae = SparseAutoencoder(
        d_in=d_model,
        d_sae=d_sae,
        activation_fn=cfg.activation_fn,
        unit_norm_decoder=cfg.decoder.unit_norm,
        sparsity_mode=cfg.sparsity.mode,
        topk=cfg.sparsity.topk,
    ).to(device=device, dtype=sae_dtype)
    sae.train()

    optim = torch.optim.AdamW(
        sae.parameters(),
        lr=cfg.optim.lr,
        weight_decay=cfg.optim.weight_decay,
    )

    dl = build_dataloader(
        tokenizer=tokenizer,
        dataset_name=cfg.dataset_name,
        dataset_config=cfg.dataset_config,
        split=cfg.dataset_split,
        streaming=cfg.streaming,
        text_column=cfg.text_column,
        ctx_len=cfg.ctx_len,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        use_attention_mask=cfg.use_attention_mask,
    )

    # training loop (steps-based)
    step = 0
    t0 = time.time()
    pbar = tqdm(total=cfg.train_steps, desc="train", dynamic_ncols=True)

    # Accumulate for logging
    acc = {"recon": 0.0, "sparsity": 0.0, "dead": 0.0, "count": 0}

    data_iter = iter(dl)
    while step < cfg.train_steps:
        optim.zero_grad(set_to_none=True)

        for _ in range(cfg.grad_accum_steps):
            batch = next(data_iter)
            input_ids = batch.input_ids.to(device)
            attn = batch.attention_mask.to(device) if batch.attention_mask is not None else None

            # LLM forward is no-grad; SAE trains
            with torch.no_grad():
                hs = get_hidden_states(model, input_ids, attn, layer_idx=cfg.layer_idx)
                # flatten tokens: [B*T, d_model]
                x = hs.reshape(-1, hs.shape[-1])

            # SAE in desired dtype
            x = x.to(dtype=sae_dtype)
            x_hat, h = sae(x)

            loss, metrics = sae_loss(
                x=x,
                x_hat=x_hat,
                h=h,
                l1_lambda=cfg.sparsity.l1_lambda,
                sparsity_mode=cfg.sparsity.mode,
            )
            (loss / cfg.grad_accum_steps).backward()

            acc["recon"] += metrics.recon_mse
            acc["sparsity"] += metrics.sparsity
            acc["dead"] += metrics.dead_frac
            acc["count"] += 1

        if cfg.optim.max_grad_norm and cfg.optim.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(sae.parameters(), cfg.optim.max_grad_norm)

        optim.step()
        step += 1
        pbar.update(1)

        if step % cfg.log_every == 0:
            dt = time.time() - t0
            denom = max(1, acc["count"])
            log = {
                "step": step,
                "recon_mse": acc["recon"] / denom,
                "sparsity_frac": acc["sparsity"] / denom,
                "dead_frac": acc["dead"] / denom,
                "tokens_seen_approx": step * cfg.batch_size * cfg.ctx_len,
                "seconds": dt,
                "device": str(device),
            }
            pbar.set_postfix({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in log.items() if k != "device"})
            save_json(os.path.join(cfg.run_dir, "train_log_latest.json"), log)
            acc = {"recon": 0.0, "sparsity": 0.0, "dead": 0.0, "count": 0}

        if step % cfg.save_every == 0 or step == cfg.train_steps:
            ckpt_path = os.path.join(cfg.run_dir, "sae.pt")
            _save_checkpoint(ckpt_path, sae, optim, step)

    pbar.close()
    print(f"Done. Saved checkpoint at: {os.path.join(cfg.run_dir, 'sae.pt')}")


if __name__ == "__main__":
    main()
