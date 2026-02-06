from __future__ import annotations

import os
import argparse
import heapq
from typing import List, Tuple, Dict
from tqdm import tqdm
import torch

from .config import load_config
from .device import resolve_device, resolve_dtype
from .utils import set_seed, format_tokens_snippet
from .llm import load_llm, get_hidden_states
from .data import build_dataloader
from .sae import SparseAutoencoder


def _load_sae_from_ckpt(ckpt_path: str, d_in: int, d_sae: int, cfg, device, sae_dtype):
    sae = SparseAutoencoder(
        d_in=d_in,
        d_sae=d_sae,
        activation_fn=cfg.activation_fn,
        unit_norm_decoder=cfg.decoder.unit_norm,
        sparsity_mode=cfg.sparsity.mode,
        topk=cfg.sparsity.topk,
    ).to(device=device, dtype=sae_dtype)
    obj = torch.load(ckpt_path, map_location="cpu")
    sae.load_state_dict(obj["sae_state"])
    sae.eval()
    return sae, int(obj.get("step", -1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    device = resolve_device(cfg.device)
    sae_dtype = resolve_dtype(cfg.sae_dtype)

    bundle = load_llm(cfg.model_name, cfg.llm_dtype, device)
    tokenizer, model, d_model = bundle.tokenizer, bundle.model, bundle.d_model

    d_sae = cfg.d_sae_multiplier * d_model
    sae, step = _load_sae_from_ckpt(args.ckpt, d_in=d_model, d_sae=d_sae, cfg=cfg, device=device, sae_dtype=sae_dtype)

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

    # Track only first N features for MVP
    n_feat = min(cfg.interpret.features_to_track, d_sae)
    topk_per_feat = cfg.interpret.topk_per_feature
    window = cfg.interpret.window_tokens

    # heaps: list of min-heaps, each stores (score, snippet)
    heaps: List[List[Tuple[float, str]]] = [[] for _ in range(n_feat)]

    pbar = tqdm(total=cfg.interpret.max_batches, desc="interpret", dynamic_ncols=True)

    with torch.no_grad():
        for b_idx, batch in enumerate(dl):
            if b_idx >= cfg.interpret.max_batches:
                break

            input_ids = batch.input_ids.to(device)
            attn = batch.attention_mask.to(device) if batch.attention_mask is not None else None

            hs = get_hidden_states(model, input_ids, attn, layer_idx=cfg.layer_idx)  # [B,T,D]
            B, T, D = hs.shape

            x = hs.reshape(-1, D).to(dtype=sae_dtype)  # [B*T,D]
            # latents: [B*T, d_sae]
            _, h = sae(x)
            h = h[:, :n_feat]  # [N, n_feat]

            # Find top token positions per feature within this batch cheaply:
            # For each feature j, take top-m token activations (m=topk_per_feat)
            # Then update global heaps.
            m = min(topk_per_feat, h.shape[0])
            # h.T: [n_feat, N]
            ht = h.transpose(0, 1)  # [n_feat, N]
            top_vals, top_idx = torch.topk(ht, k=m, dim=1)  # each row feature -> top tokens

            # prepare CPU copies for snippet creation
            input_ids_cpu = batch.input_ids.cpu()

            for j in range(n_feat):
                for rank in range(m):
                    score = float(top_vals[j, rank].item())
                    idx = int(top_idx[j, rank].item())  # 0..B*T-1
                    b = idx // T
                    t = idx % T
                    ids_1d = input_ids_cpu[b].tolist()
                    snippet = format_tokens_snippet(tokenizer, ids_1d, center_idx=t, window=window)

                    heap = heaps[j]
                    if len(heap) < topk_per_feat:
                        heapq.heappush(heap, (score, snippet))
                    else:
                        if score > heap[0][0]:
                            heapq.heapreplace(heap, (score, snippet))

            pbar.update(1)

    pbar.close()

    # Write markdown report
    os.makedirs(cfg.run_dir, exist_ok=True)
    report_path = os.path.join(cfg.run_dir, f"feature_report_step_{step}.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# SAE Feature Report\n\n")
        f.write(f"- Model: `{cfg.model_name}`\n")
        f.write(f"- Layer idx: `{cfg.layer_idx}`\n")
        f.write(f"- SAE: d_in={d_model}, d_sae={d_sae}, activation={cfg.activation_fn}, sparsity={cfg.sparsity.mode}\n")
        f.write(f"- Tracked features: {n_feat}\n")
        f.write(f"- Checkpoint step: {step}\n\n")

        for j in range(n_feat):
            items = sorted(heaps[j], key=lambda x: x[0], reverse=True)
            f.write(f"## Feature {j}\n\n")
            for score, snippet in items:
                f.write(f"- **{score:.4f}** — {snippet}\n")
            f.write("\n")

    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
