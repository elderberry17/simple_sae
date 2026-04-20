from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def map_activation_fn(name: str):
    name = name.lower()
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    raise ValueError(f"Unknown activation_fn: {name}")


@dataclass
class SAEMetrics:
    recon_mse: float
    sparsity: float
    dead_frac: float


class SparseAutoencoder(nn.Module):
    """
    SAE: x -> h_sparse -> x_hat
    x: [N, d_in]
    """
    def __init__(
        self,
        d_in: int,
        d_sae: int,
        activation_fn: str = "relu",
        unit_norm_decoder: bool = True,
        sparsity_mode: str = "l1",      # "l1" | "topk"
        topk: int = 32,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.activation_fn_name = activation_fn
        self.act = map_activation_fn(activation_fn)
        self.unit_norm_decoder = unit_norm_decoder
        self.sparsity_mode = sparsity_mode.lower()
        self.topk = int(topk)

        self.W_enc = nn.Parameter(torch.empty(d_in, d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.empty(d_sae, d_in))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

        nn.init.kaiming_uniform_(self.W_enc, a=0.2)
        nn.init.kaiming_uniform_(self.W_dec, a=0.2)

    def _maybe_unit_norm_decoder(self):
        if not self.unit_norm_decoder:
            return
        with torch.no_grad():
            norms = self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
            self.W_dec.div_(norms)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, d_in]
        z = (x - self.b_dec) @ self.W_enc + self.b_enc
        h = self.act(z)
        if self.sparsity_mode == "topk":
            # keep top-k per row
            k = min(self.topk, h.shape[-1])
            topv, topi = torch.topk(h, k=k, dim=-1)
            mask = torch.zeros_like(h)
            mask.scatter_(dim=-1, index=topi, value=1.0)
            h = h * mask
        return h

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self._maybe_unit_norm_decoder()
        h = self.encode(x)
        x_hat = self.decode(h)
        return x_hat, h


def sae_loss(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    h: torch.Tensor,
    l1_lambda: float,
    sparsity_mode: str,
) -> Tuple[torch.Tensor, SAEMetrics]:
    # Reconstruction
    recon = F.mse_loss(x_hat, x)

    # Sparsity penalty (only for l1 mode)
    sparsity_mode = sparsity_mode.lower()
    if sparsity_mode == "l1":
        l1 = h.abs().mean()
        loss = recon + l1_lambda * l1
    else:
        loss = recon

    # Metrics
    with torch.no_grad():
        # sparsity: fraction of near-zeros
        eps = 1e-6
        sparsity = (h.abs() < eps).float().mean().item()
        # dead feature: feature with all zeros in batch
        dead = (h.abs().sum(dim=0) < eps).float().mean().item()
        metrics = SAEMetrics(
            recon_mse=float(recon.item()),
            sparsity=float(sparsity),
            dead_frac=float(dead),
        )

    return loss, metrics
