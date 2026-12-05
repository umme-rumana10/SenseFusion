"""Uncertainty quantification, temperature scaling, split-conformal intervals, and abstention.

Provides:
    - Temperature scaling fitted on Validation ensemble logits (minimizing NLL).
    - Expected Calibration Error (ECE) & reliability diagram bin statistics.
    - Split-conformal calibration of heteroscedastic + epistemic reconstruction
      intervals fitted on Validation subjects for nominal 90% coverage (alpha=0.10).
    - Validation-tuned abstention entropy threshold and Test risk-coverage curve.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.failures import MODALITIES


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_y: np.ndarray,
    init_temp: float = 1.0,
) -> float:
    """Fit scalar temperature T > 0 on Validation logits by minimizing NLL."""
    logits_t = torch.from_numpy(val_logits.astype(np.float32))
    y_t = torch.from_numpy(val_y.astype(np.int64))

    log_temp = torch.nn.Parameter(torch.tensor([np.log(max(init_temp, 1e-2))], dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=60)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = F.cross_entropy(logits_t / temp, y_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    best_t = float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())
    return best_t


def compute_ece(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability stats."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, float]] = []
    n = max(len(y_true), 1)

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_out.append(
                {
                    "bin_low": float(lo),
                    "bin_high": float(hi),
                    "count": 0,
                    "accuracy": 0.0,
                    "confidence": float((lo + hi) / 2.0),
                }
            )
            continue
        acc = float(np.mean(accuracies[mask]))
        conf = float(np.mean(confidences[mask]))
        ece += (cnt / n) * abs(acc - conf)
        bins_out.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": cnt,
                "accuracy": acc,
                "confidence": conf,
            }
        )

    return {"ece": float(ece), "bins": bins_out}


def fit_split_conformal(
    val_recon_mean: dict[str, np.ndarray],
    val_recon_std: dict[str, np.ndarray],
    val_targets: dict[str, np.ndarray],
    alpha: float = 0.10,
) -> dict[str, float]:
    """Fit per-modality split-conformal multipliers q_m on Validation normalized residuals.

    Nonconformity score: s = |y - mu| / sigma.
    Nominal interval [mu - q_m * sigma, mu + q_m * sigma] targets (1 - alpha) coverage.
    """
    q_by_mod: dict[str, float] = {}
    for mod in MODALITIES:
        mu = val_recon_mean[mod]
        std = np.maximum(val_recon_std[mod], 1e-4)
        tgt = val_targets[mod][:, :, : mu.shape[2]]
        # Window-level/sample-level normalized errors flattened across Validation samples
        scores = np.abs(tgt - mu) / std
        flat = scores.reshape(-1)
        n = len(flat)
        if n == 0:
            q_by_mod[mod] = 1.645
            continue
        # Finite-sample conformal quantile level
        q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
        q_val = float(np.quantile(flat, q_level))
        q_by_mod[mod] = max(0.1, q_val)
    return q_by_mod


def evaluate_interval_coverage(
    recon_mean: dict[str, np.ndarray],
    recon_std: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    q_by_mod: dict[str, float],
) -> dict[str, dict[str, float]]:
    """Compute empirical interval coverage and RMSE per modality on held-out Test data."""
    out: dict[str, dict[str, float]] = {}
    for mod in MODALITIES:
        mu = recon_mean[mod]
        std = np.maximum(recon_std[mod], 1e-4)
        tgt = targets[mod][:, :, : mu.shape[2]]
        q = float(q_by_mod.get(mod, 1.645))
        half_width = q * std
        covered = (np.abs(tgt - mu) <= half_width).astype(np.float64)
        rmse = float(np.sqrt(np.mean((tgt - mu) ** 2)))
        out[mod] = {
            "coverage": float(np.mean(covered)),
            "mean_half_width": float(np.mean(half_width)),
            "rmse": rmse,
        }
    return out


def select_abstain_threshold(
    val_entropies: np.ndarray,
    val_correct: np.ndarray,
    target_val_coverage: float = 0.85,
) -> float:
    """Select predictive entropy threshold on Validation to reject high-risk predictions.

    Finds the threshold yielding the highest selective accuracy among thresholds
    keeping at least `target_val_coverage` of clean/mixed validation samples.
    """
    order = np.argsort(val_entropies)
    sorted_ent = val_entropies[order]
    sorted_corr = val_correct[order].astype(np.float64)
    n = len(sorted_ent)
    if n == 0:
        return 1.5

    min_k = max(1, int(np.floor(target_val_coverage * n)))
    cum_acc = np.cumsum(sorted_corr) / np.arange(1, n + 1)
    # Candidate cutoffs between min_k and n
    best_k = min_k + int(np.argmax(cum_acc[min_k - 1 :]))
    return float(sorted_ent[min(best_k - 1, n - 1)])


def compute_risk_coverage_curve(
    entropies: np.ndarray,
    correct: np.ndarray,
    n_points: int = 20,
) -> dict[str, list[float]]:
    """Compute accuracy & risk vs. coverage sorted from lowest to highest entropy."""
    order = np.argsort(entropies)
    sorted_corr = correct[order].astype(np.float64)
    sorted_ent = entropies[order]
    n = len(sorted_corr)
    if n == 0:
        return {"coverage": [], "accuracy": [], "risk": [], "threshold": []}

    fracs = np.linspace(0.1, 1.0, n_points)
    coverages, accuracies, risks, thresholds = [], [], [], []
    for f in fracs:
        k = max(1, int(round(f * n)))
        acc = float(np.mean(sorted_corr[:k]))
        coverages.append(float(k / n))
        accuracies.append(acc)
        risks.append(1.0 - acc)
        thresholds.append(float(sorted_ent[k - 1]))
    return {
        "coverage": coverages,
        "accuracy": accuracies,
        "risk": risks,
        "threshold": thresholds,
    }
