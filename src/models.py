"""Multimodal neural architecture for SenseFusion (PyTorch, CPU-friendly).

Architecture:
    - Per-modality 1D-CNN encoders (HAND/CHEST/ANKLE: 9 ch, HR: 2 ch) mapping
      each 2 s (100-sample @ 50 Hz) window to a shared 64-d latent space with
      learned modality embeddings.
    - GroupNorm instead of BatchNorm so B=1 causal streaming behaves identically
      to batched training and introduces zero cross-sample coupling.
    - Reliability-weighted masked fusion: modalities with weight 0 have exact
      zero influence on the fused latent and classification logits.
    - Leave-one-modality-out cross-modal reconstruction decoders: for every
      modality m, decode mean and log-variance from the fused representation of
      ONLY the OTHER modalities (M \\ {m}), guaranteeing zero self-leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.failures import MODALITIES

LATENT_DIM = 64
WINDOW_SAMPLES = 100
NUM_CLASSES = 12
MODALITY_IN_CHANNELS: dict[str, int] = {
    "HAND": 9,
    "CHEST": 9,
    "ANKLE": 9,
    "HR": 2,  # (hr_bpm_norm, hr_age_sec)
}
# HR reconstruction predicts channel 0 (hr_bpm_norm); channel 1 is causal age metadata
MODALITY_TARGET_CHANNELS: dict[str, int] = {
    "HAND": 9,
    "CHEST": 9,
    "ANKLE": 9,
    "HR": 1,
}


@dataclass(frozen=True)
class LossWeights:
    """Weights for the joint classification + heteroscedastic NLL + consistency objective."""

    ce: float = 1.0
    recon_nll: float = 0.5
    latent_consistency: float = 0.1


class ModalityEncoder(nn.Module):
    """Lightweight 1D-CNN encoder mapping (B, T, C) -> (B, latent_dim)."""

    def __init__(self, in_channels: int, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.MaxPool1d(2),  # 100 -> 50
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.MaxPool1d(2),  # 50 -> 25
            nn.Conv1d(64, latent_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, latent_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, C, T)
        return self.net(x.transpose(1, 2))


class ModalityDecoder(nn.Module):
    """Lightweight 1D upsampling-conv decoder outputting (mean, logvar) of shape (B, T, out_ch)."""

    def __init__(self, out_channels: int, latent_dim: int = LATENT_DIM, seq_len: int = WINDOW_SAMPLES) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.out_channels = out_channels
        self.init_len = seq_len // 4  # 25 for T=100
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 32 * self.init_len),
            nn.GELU(),
        )
        self.conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),  # 25 -> 50
            nn.Conv1d(32, 24, kernel_size=3, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),  # 50 -> 100
            nn.Conv1d(24, out_channels * 2, kernel_size=3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = z.shape[0]
        h = self.fc(z).view(B, 32, self.init_len)
        out = self.conv(h)
        if out.shape[-1] != self.seq_len:
            out = F.interpolate(out, size=self.seq_len, mode="linear", align_corners=False)
        out = out.transpose(1, 2)  # (B, T, 2 * out_ch)
        mean, logvar = torch.split(out, self.out_channels, dim=-1)
        logvar = torch.clamp(logvar, min=-6.0, max=6.0)
        return mean, logvar


class SenseFusionNet(nn.Module):
    """Multimodal missing-sensor fusion, cross-modal reconstruction, and activity model."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        latent_dim: int = LATENT_DIM,
        seq_len: int = WINDOW_SAMPLES,
        in_channels: Mapping[str, int] | None = None,
        target_channels: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.seq_len = seq_len
        self.in_channels = dict(in_channels) if in_channels is not None else dict(MODALITY_IN_CHANNELS)
        self.target_channels = (
            dict(target_channels) if target_channels is not None else dict(MODALITY_TARGET_CHANNELS)
        )

        self.encoders = nn.ModuleDict(
            {m: ModalityEncoder(self.in_channels[m], latent_dim) for m in MODALITIES}
        )
        self.decoders = nn.ModuleDict(
            {m: ModalityDecoder(self.target_channels[m], latent_dim, seq_len) for m in MODALITIES}
        )
        # Learned modality embeddings in shared latent space
        self.modality_embeddings = nn.ParameterDict(
            {m: nn.Parameter(torch.randn(1, latent_dim) * 0.02) for m in MODALITIES}
        )
        self.latent_norm = nn.LayerNorm(latent_dim)

        # Learned fallback context when all OTHER modalities are unavailable
        self.empty_context = nn.Parameter(torch.zeros(1, latent_dim))

        # Modality-conditioned context projection before decoding
        self.context_proj = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.GELU(),
            nn.LayerNorm(latent_dim),
        )

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def encode_modalities(
        self,
        inputs: Mapping[str, torch.Tensor],
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Encode each modality to (B, 4, D); zeroed-out when weight == 0."""
        latents = []
        for idx, mod in enumerate(MODALITIES):
            w_m = weights[:, idx].view(-1, 1, 1)
            # Zero input cleanly when masked so NaNs or arbitrary values cannot leak
            x_clean = torch.where(w_m > 0.0, torch.nan_to_num(inputs[mod], nan=0.0), torch.zeros_like(inputs[mod]))
            z_raw = self.encoders[mod](x_clean) + self.modality_embeddings[mod]
            z_m = self.latent_norm(z_raw)
            # Multiply by indicator (w_m > 0) so masked modalities emit exact 0
            active = (weights[:, idx] > 0.0).float().unsqueeze(-1)
            latents.append(z_m * active)
        return torch.stack(latents, dim=1)  # (B, 4, D)

    def fuse_latents(
        self,
        latents: torch.Tensor,
        weights: torch.Tensor,
        exclude_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reliability-weighted fusion over active modalities, optionally excluding exclude_idx."""
        w = weights.clone()
        if exclude_idx is not None:
            w[:, exclude_idx] = 0.0
        w_sum = w.sum(dim=1, keepdim=True)  # (B, 1)
        has_context = (w_sum > 1e-6).float()
        w_norm = w / torch.clamp(w_sum, min=1e-6)
        z_weighted = torch.sum(latents * w_norm.unsqueeze(-1), dim=1)  # (B, D)
        z_fused = has_context * z_weighted + (1.0 - has_context) * self.empty_context
        return z_fused, has_context.squeeze(-1)

    def forward(
        self,
        inputs: Mapping[str, torch.Tensor],
        weights: torch.Tensor | None = None,
    ) -> dict[str, object]:
        """Forward pass returning logits, fused latent, per-modality latents, and LOO reconstructions.

        Args:
            inputs: Dict mapping modality name -> tensor (B, T, C).
            weights: Optional tensor (B, 4) of modality weights in [0, 1].
                     If None, defaults to all ones.
        """
        B = next(iter(inputs.values())).shape[0]
        device = next(iter(inputs.values())).device
        if weights is None:
            weights = torch.ones((B, len(MODALITIES)), dtype=torch.float32, device=device)

        latents = self.encode_modalities(inputs, weights)  # (B, 4, D)
        z_fused, _ = self.fuse_latents(latents, weights, exclude_idx=None)
        logits = self.classifier(z_fused)

        recon_mean: dict[str, torch.Tensor] = {}
        recon_logvar: dict[str, torch.Tensor] = {}
        loo_latents: dict[str, torch.Tensor] = {}
        has_other_ctx: dict[str, torch.Tensor] = {}

        for m_idx, mod in enumerate(MODALITIES):
            # Strictly exclude modality m_idx so recon[m] cannot see inputs[m]
            z_other, has_ctx = self.fuse_latents(latents, weights, exclude_idx=m_idx)
            target_emb = self.modality_embeddings[mod].expand(B, -1)
            dec_in = self.context_proj(torch.cat([z_other, target_emb], dim=-1))
            mean_m, logvar_m = self.decoders[mod](dec_in)
            recon_mean[mod] = mean_m
            recon_logvar[mod] = logvar_m
            loo_latents[mod] = z_other
            has_other_ctx[mod] = has_ctx

        return {
            "logits": logits,
            "z_fused": z_fused,
            "latents": latents,
            "recon_mean": recon_mean,
            "recon_logvar": recon_logvar,
            "loo_latents": loo_latents,
            "has_other_ctx": has_other_ctx,
        }

    def classify_only(
        self,
        inputs: Mapping[str, torch.Tensor],
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode, fuse, and classify without running decoders (fast inference path)."""
        B = next(iter(inputs.values())).shape[0]
        device = next(iter(inputs.values())).device
        if weights is None:
            weights = torch.ones((B, len(MODALITIES)), dtype=torch.float32, device=device)
        latents = self.encode_modalities(inputs, weights)
        z_fused, _ = self.fuse_latents(latents, weights, exclude_idx=None)
        return self.classifier(z_fused)


def sample_modality_dropout_mask(
    batch_size: int,
    p_drop: float = 0.30,
    device: torch.device | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample binary modality masks (B, 4), guaranteeing >= 1 active modality per row."""
    n_mods = len(MODALITIES)
    keep = (
        torch.rand((batch_size, n_mods), generator=generator, device=device) >= p_drop
    ).float()
    # Guarantee at least one active modality per sample
    empty_rows = keep.sum(dim=1) == 0
    if empty_rows.any():
        n_empty = int(empty_rows.sum().item())
        rand_idx = torch.randint(
            0, n_mods, (n_empty,), generator=generator, device=device
        )
        keep[empty_rows, rand_idx] = 1.0
    return keep


def heteroscedastic_gaussian_nll(
    target: torch.Tensor,
    mean: torch.Tensor,
    logvar: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute mean heteroscedastic Gaussian NLL: 0.5 * (logvar + (target - mean)^2 / exp(logvar))."""
    inv_var = torch.exp(-logvar)
    nll = 0.5 * (logvar + (target - mean) ** 2 * inv_var)
    per_sample = nll.mean(dim=(1, 2))
    if mask is not None:
        denom = torch.clamp(mask.sum(), min=1.0)
        return (per_sample * mask).sum() / denom
    return per_sample.mean()


def compute_multitask_loss(
    outputs: dict[str, object],
    clean_targets: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    active_weights: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    loss_weights: LossWeights = LossWeights(),
) -> dict[str, torch.Tensor]:
    """Compute joint classification CE + cross-modal reconstruction NLL + latent consistency."""
    logits: torch.Tensor = outputs["logits"]  # type: ignore[assignment]
    recon_mean: dict[str, torch.Tensor] = outputs["recon_mean"]  # type: ignore[assignment]
    recon_logvar: dict[str, torch.Tensor] = outputs["recon_logvar"]  # type: ignore[assignment]
    latents: torch.Tensor = outputs["latents"]  # type: ignore[assignment]
    loo_latents: dict[str, torch.Tensor] = outputs["loo_latents"]  # type: ignore[assignment]
    has_other_ctx: dict[str, torch.Tensor] = outputs["has_other_ctx"]  # type: ignore[assignment]

    ce_loss = F.cross_entropy(logits, y, weight=class_weights)

    nll_terms = []
    cons_terms = []
    for m_idx, mod in enumerate(MODALITIES):
        tgt_ch = recon_mean[mod].shape[-1]
        target = clean_targets[mod][:, :, :tgt_ch]
        ctx_mask = has_other_ctx[mod]
        nll_m = heteroscedastic_gaussian_nll(
            target, recon_mean[mod], recon_logvar[mod], mask=ctx_mask
        )
        nll_terms.append(nll_m)

        # Align individual healthy modality latent with LOO cross-modal context
        both_valid = ((active_weights[:, m_idx] > 0.5) & (ctx_mask > 0.5)).float()
        if both_valid.sum() > 0:
            diff_sq = F.mse_loss(latents[:, m_idx], loo_latents[mod].detach(), reduction="none").mean(dim=-1)
            cons_terms.append((diff_sq * both_valid).sum() / torch.clamp(both_valid.sum(), min=1.0))

    recon_loss = torch.stack(nll_terms).mean()
    cons_loss = (
        torch.stack(cons_terms).mean()
        if cons_terms
        else torch.tensor(0.0, device=logits.device)
    )
    total = (
        loss_weights.ce * ce_loss
        + loss_weights.recon_nll * recon_loss
        + loss_weights.latent_consistency * cons_loss
    )
    return {
        "loss": total,
        "ce_loss": ce_loss,
        "recon_nll": recon_loss,
        "consistency_loss": cons_loss,
    }
