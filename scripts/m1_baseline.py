"""M1 Plain Baseline Classifier & Epoch Cost Benchmark.

Trains a small concatenation-based 1D-CNN across all 4 modalities (no modality
dropout, no reconstruction, no reliability weighting) on TRAIN subjects to:
  1. Establish clean all-sensor baseline accuracy and macro-F1 on VAL and TEST
     (reported per subject and averaged).
  2. Measure how badly a standard multimodal classifier degrades under single-
     modality dropout with naive zero-fill / train-mean-fill.
  3. Benchmark 1-epoch CPU/GPU runtime to project 5-model ensemble cost.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    ACTIVITY_IDS,
    DEFAULT_PROCESSED_DIR,
    PAMAP2Dataset,
    TRAIN_STRIDE,
    load_cached_split,
    load_continuous_segments,
    slice_windows_from_segments,
)
from src.failures import MODALITIES, FailureType, inject_failure_stream


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PlainConcatCNN(nn.Module):
    """Simple baseline: small 1D-CNN per modality concatenated into a linear head."""

    def __init__(self, num_classes: int = len(ACTIVITY_IDS)) -> None:
        super().__init__()
        self.encoders = nn.ModuleDict(
            {
                "HAND": self._make_enc(9),
                "CHEST": self._make_enc(9),
                "ANKLE": self._make_enc(9),
                "HR": self._make_enc(2),
            }
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _make_enc(in_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        feats = []
        for mod in MODALITIES:
            # Input shape (B, T, C) -> Conv1d expects (B, C, T)
            x = obs[mod].transpose(1, 2)
            feats.append(self.encoders[mod](x))
        return self.head(torch.cat(feats, dim=-1))


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    data: dict[str, np.ndarray],
    device: torch.device,
    zero_modality: str | None = None,
    segments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate model on a split, reporting overall and per-subject metrics."""
    model.eval()
    if zero_modality is not None and segments is not None:
        corrupted_segs = []
        for seg in segments:
            s_copy = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in seg.items()}
            res = inject_failure_stream(s_copy[zero_modality], zero_modality, FailureType.DROPOUT, mode="zero")
            s_copy[zero_modality] = res.stream
            corrupted_segs.append(s_copy)
        eval_data, _ = slice_windows_from_segments(corrupted_segs, stride=TRAIN_STRIDE)
    else:
        eval_data = data

    loader = DataLoader(PAMAP2Dataset(eval_data, fault_config=None), batch_size=256, shuffle=False)
    preds, targets, sids = [], [], []
    for batch in loader:
        obs = {m: batch["observed"][m].to(device) for m in MODALITIES}
        logits = model(obs)
        preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
        targets.append(batch["y"].numpy())
        sids.append(batch["subject_id"].numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    subj = np.concatenate(sids)

    per_subject: dict[str, dict[str, float]] = {}
    for sid in sorted(np.unique(subj).tolist()):
        m = subj == sid
        per_subject[str(sid)] = {
            "accuracy": float(accuracy_score(y_true[m], y_pred[m])),
            "macro_f1": float(f1_score(y_true[m], y_pred[m], average="macro", zero_division=0)),
            "n_windows": int(np.sum(m)),
        }

    return {
        "overall": {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "n_windows": int(len(y_true)),
        },
        "per_subject": per_subject,
    }


def main() -> int:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__}")

    train_data, meta = load_cached_split("train", DEFAULT_PROCESSED_DIR)
    val_data, _ = load_cached_split("val", DEFAULT_PROCESSED_DIR)
    test_data, _ = load_cached_split("test", DEFAULT_PROCESSED_DIR)
    test_segments = load_continuous_segments("test", DEFAULT_PROCESSED_DIR)

    train_loader = DataLoader(
        PAMAP2Dataset(train_data, fault_config=None),
        batch_size=128,
        shuffle=True,
        drop_last=False,
    )

    class_weights = torch.tensor(meta["class_weights"], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    model = PlainConcatCNN(num_classes=len(ACTIVITY_IDS)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PlainConcatCNN parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    n_epochs = 15
    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    epoch_times: list[float] = []

    for epoch in range(1, n_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            obs = {m: batch["observed"][m].to(device) for m in MODALITIES}
            y = batch["y"].to(device)
            optimizer.zero_grad()
            loss = criterion(model(obs), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
        dt = time.perf_counter() - t0
        epoch_times.append(dt)

        val_res = evaluate_split(model, val_data, device)
        val_acc = val_res["overall"]["accuracy"]
        val_f1 = val_res["overall"]["macro_f1"]
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 5, 10, n_epochs):
            print(
                f"Epoch {epoch:2d}/{n_epochs} | loss={total_loss / len(train_data['y']):.4f} "
                f"| val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | time={dt:.2f}s"
            )

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_dir / "m1_plain_baseline.pt")

    val_clean = evaluate_split(model, val_data, device)
    test_clean = evaluate_split(model, test_data, device)
    test_zero_dropouts = {
        f"zero_{mod}": evaluate_split(
            model, test_data, device, zero_modality=mod, segments=test_segments
        )
        for mod in MODALITIES
    }

    mean_epoch_s = float(np.mean(epoch_times))
    results = {
        "device": str(device),
        "n_params": n_params,
        "mean_epoch_seconds": round(mean_epoch_s, 3),
        "projected_5_model_ensemble_minutes_25_epochs": round((mean_epoch_s * 25 * 5) / 60.0, 2),
        "val_clean": val_clean,
        "test_clean": test_clean,
        "test_zero_fill_single_dropout": test_zero_dropouts,
    }

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "m1_baselines.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n--- M1 Plain Baseline Summary (Test) ---")
    print(
        f"Clean Test Overall: acc={test_clean['overall']['accuracy']:.4f}, "
        f"macro_f1={test_clean['overall']['macro_f1']:.4f}"
    )
    for sid, m in test_clean["per_subject"].items():
        print(f"  Subject {sid}: acc={m['accuracy']:.4f}, macro_f1={m['macro_f1']:.4f} (n={m['n_windows']})")
    print("Naive Zero-Fill Dropout (Test Overall):")
    for k, v in test_zero_dropouts.items():
        print(f"  {k:12s}: acc={v['overall']['accuracy']:.4f}, macro_f1={v['overall']['macro_f1']:.4f}")
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
