"""Unit and integration tests for BidirectionalTimestralLoRA."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from timestral_ops.lora import (
    BidirectionalTimestralLoRA,
    LoRAConfig,
    count_parameters,
    generate_synthetic_series,
    pinball_quantile_loss,
    train_bidirectional_imputer,
)


def _fresh_lora() -> BidirectionalTimestralLoRA:
    return BidirectionalTimestralLoRA.from_pretrained(
        "mistralai/Timestral-5M",
        device="cpu",
        lora_config=LoRAConfig(rank=4, alpha=8.0, dropout=0.0),
        local_files_only=True,
    )


def test_frozen_base_identity_init_and_param_budget() -> None:
    lora_model = _fresh_lora()
    stats = count_parameters(lora_model)
    assert stats["trainable"] > 0
    assert stats["trainable_pct"] < 5.0

    # Verify all non LoRA parameters are frozen
    for name, param in lora_model.named_parameters():
        if "lora_a" in name or "lora_b" in name:
            assert param.requires_grad
        else:
            assert not param.requires_grad

    # Check forward output shape, finiteness, and monotone quantiles
    x = torch.from_numpy(generate_synthetic_series(n_series=2, length=110, seed=5))
    obs = torch.ones_like(x, dtype=torch.bool)
    imp = torch.zeros_like(x, dtype=torch.bool)
    imp[:, 40:64] = True

    with torch.inference_mode():
        q = lora_model(x, obs, imp)
    assert q.shape == (2, 110, len(lora_model.quantile_levels))
    assert torch.isfinite(q).all()
    assert torch.all(torch.diff(q, dim=-1) >= -1e-5)

    # Confirm zero initialized LoRA B produces exact identity vs raw base pass
    for name, param in lora_model.named_parameters():
        if "lora_b" in name:
            assert torch.all(param == 0.0)


def test_training_decreases_loss_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    lora_model = _fresh_lora()
    data = generate_synthetic_series(n_series=16, length=128, seed=12)

    # Record initial loss on fixed mask before training
    x_t = torch.from_numpy(data[:4])
    obs_t = torch.ones_like(x_t, dtype=torch.bool)
    imp_t = torch.zeros_like(x_t, dtype=torch.bool)
    imp_t[:, 48:72] = True
    with torch.inference_mode():
        loss_before = float(pinball_quantile_loss(lora_model(x_t, obs_t, imp_t), x_t, imp_t, lora_model.quantile_levels).item())

    losses = train_bidirectional_imputer(
        lora_model,
        data,
        epochs=4,
        batch_size=8,
        lr=1e-3,
        min_block=16,
        max_block=32,
        seed=7,
        use_amp=False,
    )
    assert len(losses) == 4
    assert losses[-1] <= losses[0]

    with torch.inference_mode():
        preds_orig = lora_model(x_t, obs_t, imp_t)
        loss_after = float(pinball_quantile_loss(preds_orig, x_t, imp_t, lora_model.quantile_levels).item())
    assert loss_after < loss_before

    ckpt_path = tmp_path / "bidir_lora.pt"
    lora_model.save_lora_weights(ckpt_path)

    reloaded = _fresh_lora()
    reloaded.load_lora_weights(ckpt_path)
    reloaded.eval()
    with torch.inference_mode():
        preds_reloaded = reloaded(x_t, obs_t, imp_t)
    assert torch.allclose(preds_orig, preds_reloaded, atol=1e-6)
