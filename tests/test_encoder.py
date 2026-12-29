"""Unit and integration tests for TimestralEncoder."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from timestral_icl.encoder import RandomConvFeatureExtractor, TimestralEncoder


@pytest.fixture(scope="module")
def encoder() -> TimestralEncoder:
    return TimestralEncoder.from_pretrained(
        "mistralai/Timestral-5M",
        device="cpu",
        local_files_only=True,
    )


def test_causal_vs_bidirectional_attention(encoder: TimestralEncoder) -> None:
    rng = np.random.default_rng(7)
    x_a = rng.standard_normal((1, 1, 128)).astype(np.float32)
    x_b = x_a.copy()
    # Perturb only the final patch (steps 96..128)
    x_b[:, :, 96:] += 5.0

    causal_a = encoder.encode(x_a, bidirectional=False, global_norm=False).patch_embeddings
    causal_b = encoder.encode(x_b, bidirectional=False, global_norm=False).patch_embeddings
    # First patch must remain identical under causal masking and causal scaling
    assert torch.allclose(causal_a[:, :, 0, :], causal_b[:, :, 0, :], atol=1e-5)

    bidir_a = encoder.encode(x_a, bidirectional=True, global_norm=True).patch_embeddings
    bidir_b = encoder.encode(x_b, bidirectional=True, global_norm=True).patch_embeddings
    # Under bidirectional attention, perturbing future patches changes earlier patches
    assert not torch.allclose(bidir_a[:, :, 0, :], bidir_b[:, :, 0, :], atol=1e-4)


def test_multilayer_multivariate_and_nan_mask(encoder: TimestralEncoder) -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((2, 3, 100)).astype(np.float32)
    # Introduce NaN gap covering an entire interior patch and partial padding
    x[0, 1, 32:64] = np.nan
    obs_mask = np.ones_like(x, dtype=bool)
    obs_mask[1, 2, 0:10] = False

    out = encoder.encode(x, observation_mask=obs_mask, bidirectional=True, layers="all", global_norm=True)
    # Length 100 pads left to 128 -> 4 patches of size 32
    assert out.patch_embeddings.shape == (2, 3, 4, encoder.d_model)
    assert len(out.layer_embeddings) == encoder.num_layers
    assert torch.isfinite(out.patch_embeddings).all()
    assert out.patch_valid_mask.shape == (2, 3, 4)


def test_continuous_float_timestamps(encoder: TimestralEncoder) -> None:
    t_reg = np.arange(128, dtype=np.float64)
    t_irreg = t_reg.copy()
    t_irreg[64:] += 12.5
    # Non identical patches so RoPE attention weighting visibly shifts embeddings
    x = (np.sin(2.0 * np.pi * t_reg / 96.0) + 0.01 * t_reg).astype(np.float32)

    emb_reg = encoder.encode(x, bidirectional=True, timestamps=t_reg, global_norm=True).patch_embeddings
    emb_irreg = encoder.encode(x, bidirectional=True, timestamps=t_irreg, global_norm=True).patch_embeddings
    assert torch.isfinite(emb_irreg).all()
    assert not torch.allclose(emb_reg, emb_irreg, atol=1e-4)


def test_random_conv_extractor_deterministic_and_masked() -> None:
    rng = np.random.default_rng(3)
    emb = rng.standard_normal((4, 2, 5, 16)).astype(np.float32)
    valid = np.ones((4, 2, 5), dtype=bool)
    valid[0, 0, 3:] = False

    ext1 = RandomConvFeatureExtractor(in_channels=16, out_channels=8, seed=99)
    ext2 = RandomConvFeatureExtractor(in_channels=16, out_channels=8, seed=99)
    f1 = ext1.transform(emb, valid)
    f2 = ext2.transform(emb, valid)

    assert f1.shape == (4, 2, 8 * 3 * 3)
    assert np.allclose(f1, f2)
    assert np.isfinite(f1).all()
