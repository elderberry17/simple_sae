import argparse
import time
import torch

from sae_mvp.config import load_config
from sae_mvp.device import resolve_device, resolve_dtype
from sae_mvp.utils import set_seed
from sae_mvp.llm import load_llm, get_hidden_states
from sae_mvp.data import build_dataloader
from sae_mvp.sae import SparseAutoencoder, sae_loss


def run_once(cfg, device_str: str, steps: int = 20):
    cfg.device = device_str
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

    optim = torch.optim.AdamW(sae.parameters(), lr=cfg.optim.lr)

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

    it = iter(dl)
    # warmup
    for _ in range(3):
        batch = next(it)
        input_ids = batch.input_ids.to(device)
        attn = batch.attention_mask.to(device) if batch.attention_mask is not None else None
        with torch.no_grad():
            hs = get_hidden_states(model, input_ids, attn, layer_idx=cfg.layer_idx)
            x = hs.reshape(-1, hs.shape[-1]).to(dtype=sae_dtype)
        x_hat, h = sae(x)
        loss, _ = sae_loss(x, x_hat, h, cfg.sparsity.l1_lambda, cfg.sparsity.mode)
        loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)

    t0 = time.time()
    n_tokens = 0
    for _ in range(steps):
        batch = next(it)
        input_ids = batch.input_ids.to(device)
        attn = batch.attention_mask.to(device) if batch.attention_mask is not None else None
        with torch.no_grad():
            hs = get_hidden_states(model, input_ids, attn, layer_idx=cfg.layer_idx)
            x = hs.reshape(-1, hs.shape[-1]).to(dtype=sae_dtype)
        x_hat, h = sae(x)
        loss, _ = sae_loss(x, x_hat, h, cfg.sparsity.l1_lambda, cfg.sparsity.mode)
        loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)

        n_tokens += input_ids.numel()

    dt = time.time() - t0
    tps = n_tokens / dt
    return {"device": str(device), "seconds": dt, "tokens": n_tokens, "tokens_per_sec": tps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    results = []
    for dev in ["cpu", "mps"]:
        try:
            r = run_once(cfg, dev, steps=args.steps)
            results.append(r)
        except Exception as e:
            results.append({"device": dev, "error": str(e)})

    print("Benchmark results:")
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
