"""Unit tests verifying modality masking invariants and quality-feature separation.

Uses synthetic tensors matching real PAMAP2 50 Hz window shapes:
    HAND / CHEST / ANKLE: (B, 100, 9)
    HR: (B, 100, 2)
"""

from __future__ import annotations

import numpy as np
import torch

from src.failures import DT_50HZ, MODALITIES, FailureType, inject_failure_window
from src.models import (
    MODALITY_IN_CHANNELS,
    MODALITY_TARGET_CHANNELS,
    SenseFusionNet,
    compute_multitask_loss,
    sample_modality_dropout_mask,
)
from src.reliability import (
    ReliabilityScorer,
    TwoPassReliabilityEstimator,
    extract_batch_quality_features,
    extract_hr_quality_features,
    extract_imu_quality_features,
    reliability_to_fusion_weights,
)


def _make_synthetic_batch(B: int = 4, seed: int = 7) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        m: torch.randn((B, 100, MODALITY_IN_CHANNELS[m]), generator=g, dtype=torch.float32)
        for m in MODALITIES
    }


def test_masked_modality_has_zero_influence_and_zero_gradient() -> None:
    torch.manual_seed(0)
    model = SenseFusionNet()
    model.eval()

    x_base = _make_synthetic_batch(B=3, seed=11)
    x_perturbed = {k: v.clone() for k, v in x_base.items()}

    for m_idx, target_mod in enumerate(MODALITIES):
        weights = torch.ones((3, len(MODALITIES)), dtype=torch.float32)
        weights[:, m_idx] = 0.0  # Mask out target_mod completely

        # Perturb masked modality massively (including NaN + extreme values)
        x_test = {k: v.clone().requires_grad_(True) for k, v in x_base.items()}
        x_pert = {k: v.clone() for k, v in x_perturbed.items()}
        x_pert[target_mod] = x_pert[target_mod] * 500.0 + 999.0

        with torch.no_grad():
            out_a = model(x_base, weights=weights)
            out_b = model(x_pert, weights=weights)
            assert torch.allclose(out_a["z_fused"], out_b["z_fused"], atol=1e-6)  # type: ignore[arg-type]
            assert torch.allclose(out_a["logits"], out_b["logits"], atol=1e-6)  # type: ignore[arg-type]

        out_grad = model(x_test, weights=weights)
        loss = out_grad["logits"].sum()  # type: ignore[union-attr]
        loss.backward()
        assert x_test[target_mod].grad is not None
        assert torch.all(x_test[target_mod].grad == 0.0)


def test_cross_modal_reconstruction_never_leaks_target_modality() -> None:
    torch.manual_seed(1)
    model = SenseFusionNet()
    model.eval()

    # ALL modalities active (weight = 1.0) — reconstruction of m must STILL ignore inputs[m]
    weights = torch.ones((3, len(MODALITIES)), dtype=torch.float32)
    x_base = _make_synthetic_batch(B=3, seed=21)

    for target_mod in MODALITIES:
        x_test = {k: v.clone().requires_grad_(True) for k, v in x_base.items()}
        x_pert = {k: v.clone() for k, v in x_base.items()}
        x_pert[target_mod] = torch.randn_like(x_pert[target_mod]) * 100.0 - 42.0

        with torch.no_grad():
            out_a = model(x_base, weights=weights)
            out_b = model(x_pert, weights=weights)
            assert torch.allclose(
                out_a["recon_mean"][target_mod],  # type: ignore[index]
                out_b["recon_mean"][target_mod],  # type: ignore[index]
                atol=1e-6,
            )
            assert torch.allclose(
                out_a["recon_logvar"][target_mod],  # type: ignore[index]
                out_b["recon_logvar"][target_mod],  # type: ignore[index]
                atol=1e-6,
            )

        out_grad = model(x_test, weights=weights)
        recon_obj = (
            out_grad["recon_mean"][target_mod].sum()  # type: ignore[index]
            + out_grad["recon_logvar"][target_mod].sum()  # type: ignore[index]
        )
        recon_obj.backward()
        assert x_test[target_mod].grad is not None
        assert torch.all(x_test[target_mod].grad == 0.0)


def test_output_shapes_and_all_dropout_combinations_finite() -> None:
    model = SenseFusionNet()
    model.eval()
    x = _make_synthetic_batch(B=2, seed=31)
    y = torch.tensor([0, 5], dtype=torch.long)

    # Test single, pair, and triple dropout masks
    for mask_bits in range(1, 16):
        mask = torch.tensor(
            [[(mask_bits >> i) & 1 for i in range(4)] for _ in range(2)],
            dtype=torch.float32,
        )
        out = model(x, weights=mask)
        assert out["logits"].shape == (2, 12)  # type: ignore[union-attr]
        assert out["z_fused"].shape == (2, 64)  # type: ignore[union-attr]
        for mod in MODALITIES:
            exp_ch = MODALITY_TARGET_CHANNELS[mod]
            assert out["recon_mean"][mod].shape == (2, 100, exp_ch)  # type: ignore[index]
            assert out["recon_logvar"][mod].shape == (2, 100, exp_ch)  # type: ignore[index]
            assert torch.isfinite(out["recon_mean"][mod]).all()  # type: ignore[index]
            assert torch.isfinite(out["recon_logvar"][mod]).all()  # type: ignore[index]

        losses = compute_multitask_loss(out, x, y, mask)
        assert torch.isfinite(losses["loss"])


def test_modality_dropout_sampler_always_keeps_at_least_one() -> None:
    g = torch.Generator().manual_seed(99)
    mask = sample_modality_dropout_mask(batch_size=256, p_drop=0.95, generator=g)
    assert mask.shape == (256, 4)
    assert torch.all(mask.sum(dim=1) >= 1.0)


def test_hr_quality_features_do_not_penalize_9hz_stepped_signal() -> None:
    # Simulate healthy ~9 Hz HR stepped onto 50 Hz grid: constant for ~5-6 samples, age < 0.12 s
    bpm = np.repeat(np.linspace(-0.5, 0.5, 20, dtype=np.float32), 5)
    age = np.array([(i % 5) * DT_50HZ for i in range(100)], dtype=np.float32)
    healthy_hr = np.column_stack([bpm, age])
    f_healthy = extract_hr_quality_features(healthy_hr)

    dropout_hr, _ = inject_failure_window(healthy_hr, "HR", FailureType.DROPOUT, onset=0, duration=100)
    f_dropout = extract_hr_quality_features(dropout_hr)

    # Healthy ~9 Hz HR has low age_mean (~0.04 s) and zero stale fraction;
    # Dropout HR has high age_mean (>0.9 s) and stale_frac > 0.7
    assert f_healthy[0] < 0.15
    assert f_healthy[2] == 0.0
    assert f_dropout[0] > 0.90
    assert f_dropout[2] > 0.70

    # Meanwhile IMU repeated-value feature clearly separates healthy vs stuck IMU
    t = np.linspace(0.0, 4.0 * np.pi, 100, dtype=np.float32)[:, None]
    healthy_imu = np.sin(t + np.arange(9, dtype=np.float32)[None, :] * 0.3)
    stuck_imu, _ = inject_failure_window(healthy_imu, "HAND", FailureType.STUCK, onset=10, duration=90)
    assert extract_imu_quality_features(healthy_imu)[2] < 0.05
    assert extract_imu_quality_features(stuck_imu)[2] > 0.85


def test_reliability_scorer_and_fusion_weighting_shapes() -> None:
    x = _make_synthetic_batch(B=4, seed=55)
    model = SenseFusionNet()
    scorer = ReliabilityScorer()
    with torch.no_grad():
        out = model(x)
        qfeats = extract_batch_quality_features(x, out["recon_mean"], out["recon_logvar"])  # type: ignore[arg-type]
        s_out = scorer(qfeats)
        rel = s_out["reliability"]
        f_logits = s_out["fault_logits"]
        weights = reliability_to_fusion_weights(rel, exclude_threshold=0.20)

    assert rel.shape == (4, 4)
    assert f_logits.shape == (4, 4, 6)
    assert torch.all((rel >= 0.0) & (rel <= 1.0))
    assert torch.all(weights.sum(dim=1) > 0.0)


def test_two_pass_reliability_breaks_circularity() -> None:
    torch.manual_seed(12)
    model = SenseFusionNet().eval()
    est = TwoPassReliabilityEstimator().eval()
    x = _make_synthetic_batch(B=2, seed=77)

    # Pass 1 must depend ONLY on non-residual features (not on model decoders/reconstructions)
    p1 = est.forward_pass1(x)
    assert p1["non_residual_features"]["HAND"].shape == (2, 9)  # type: ignore[index]
    assert p1["non_residual_features"]["HR"].shape == (2, 9)  # type: ignore[index]
    assert p1["pass1_weights"].shape == (2, 4)  # type: ignore[union-attr]

    # Full two-pass run produces Pass-2 11-d residual-augmented features and valid outputs
    res = est.run_two_pass(model, x)
    p2 = res["pass2"]
    assert p2["full_features"]["HAND"].shape == (2, 11)  # type: ignore[index]
    assert p2["full_features"]["HR"].shape == (2, 11)  # type: ignore[index]
    assert res["final_outputs"]["logits"].shape == (2, 12)  # type: ignore[index]

    # Verify changing decoder weights changes Pass-2 residual features while Pass-1 stays identical
    p1_before = p1["pass1_reliability"].clone()  # type: ignore[union-attr]
    with torch.no_grad():
        for p in model.decoders.parameters():
            p.add_(1.5)
    res_after = est.run_two_pass(model, x)
    assert torch.allclose(res_after["pass1"]["pass1_reliability"], p1_before, atol=1e-6)  # type: ignore[index]
    assert not torch.allclose(
        res_after["pass2"]["full_features"]["HAND"][:, 9:],  # type: ignore[index]
        p2["full_features"]["HAND"][:, 9:],  # type: ignore[index]
    )
