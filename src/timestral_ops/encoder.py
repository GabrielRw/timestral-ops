"""Frozen patch representation extractor and GPU convolution poolers for Mistral Timestral."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from timestral.forecaster import ArrayLike, pad_to_patch
from timestral.loading import load_model
from timestral.masks import (
    build_two_stream_variate_mask,
    compute_enc_key_validity,
    enc_causal_mask,
    group_first_observed_patch,
)
from timestral.model import TimestralModel
from timestral.scaler import apply_affine_asinh_masked, instance_norm_stats


@dataclass(frozen=True)
class EncoderOutput:
    """Contextual patch representations extracted from a Timestral backbone.

    Attributes:
        patch_embeddings: Final requested layer embeddings shaped `(B, V, N_patches, D)`.
        layer_embeddings: Mapping from nonnegative layer index to `(B, V, N_patches, D)`.
        patch_valid_mask: Boolean mask shaped `(B, V, N_patches)` marking patches with
            at least one observed time step.
        loc: Per row normalization center shaped `(B, V, T_pad)`.
        scale: Per row normalization scale shaped `(B, V, T_pad)`.
    """

    patch_embeddings: Tensor
    layer_embeddings: dict[int, Tensor]
    patch_valid_mask: Tensor
    loc: Tensor
    scale: Tensor


def _upsample_short_series(
    x: np.ndarray,
    mask: np.ndarray,
    min_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Upsample short `(B, V, T)` series linearly to `min_len` while preserving gap masks."""
    b, v, t = x.shape
    if min_len <= t or t < 2:
        return x, mask

    src_grid = np.linspace(0.0, float(t - 1), t, dtype=np.float64)
    dst_grid = np.linspace(0.0, float(t - 1), min_len, dtype=np.float64)
    out_x = np.zeros((b, v, min_len), dtype=np.float32)
    out_m = np.zeros((b, v, min_len), dtype=bool)

    for bi in range(b):
        for vi in range(v):
            obs = mask[bi, vi] & np.isfinite(x[bi, vi])
            if not np.any(obs):
                continue
            out_x[bi, vi] = np.interp(dst_grid, src_grid[obs], x[bi, vi, obs]).astype(np.float32)
            nearest = np.rint(dst_grid).astype(np.int64)
            out_m[bi, vi] = obs[np.clip(nearest, 0, t - 1)]
    return out_x, out_m


class RandomConvFeatureExtractor:
    """Deterministic lightweight 1D random convolution pooler over patch tokens.

    Inspired by TS-ICL v2, this projects contextual patch sequences `(B, V, N, D)`
    through fixed seeded 1D convolutions of kernel sizes `(1, 3, 5)` and summarizes
    valid patches with proportion of positive values (PPV), mean, and max pooling.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 64,
        kernel_sizes: tuple[int, ...] = (1, 3, 5),
        seed: int = 42,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_sizes = kernel_sizes
        self.seed = seed

        rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for k in kernel_sizes:
            scale = float(1.0 / np.sqrt(in_channels * k))
            w = (rng.standard_normal((out_channels, in_channels, k)).astype(np.float32) * scale).astype(np.float32)
            b = rng.uniform(-0.1, 0.1, size=(out_channels,)).astype(np.float32)
            self.weights.append(w)
            self.biases.append(b)

    def transform(self, embeddings: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        """Transform `(B, V, N, D)` embeddings and `(B, V, N)` mask to `(B, V, F)`."""
        b, v, n, d = embeddings.shape
        if d != self.in_channels:
            raise ValueError(f"Expected embedding dim {self.in_channels}, got {d}")

        x_t = torch.from_numpy(np.asarray(embeddings, dtype=np.float32)).reshape(b * v, n, d)
        mask_t = torch.from_numpy(np.asarray(valid_mask, dtype=bool)).reshape(b * v, n)
        x_t = x_t * mask_t.unsqueeze(-1).to(x_t.dtype)
        x_seq = x_t.transpose(1, 2)

        mask_f = mask_t.to(x_t.dtype).unsqueeze(1)
        denom = mask_f.sum(dim=-1).clamp_min(1.0)
        has_valid = mask_t.any(dim=-1, keepdim=True)

        parts: list[Tensor] = []
        with torch.no_grad():
            for w_np, b_np, k in zip(self.weights, self.biases, self.kernel_sizes):
                w = torch.from_numpy(w_np)
                bias = torch.from_numpy(b_np)
                pad = k // 2
                y = F.conv1d(x_seq, w, bias=bias, padding=pad)
                ppv = ((y > 0.0).to(y.dtype) * mask_f).sum(dim=-1) / denom
                mean_val = (y * mask_f).sum(dim=-1) / denom
                y_masked = y.masked_fill(~mask_t.unsqueeze(1), float("-inf"))
                max_val = y_masked.max(dim=-1).values
                max_val = torch.where(has_valid, max_val, torch.zeros_like(max_val))
                parts.extend([ppv, mean_val, max_val])

        return torch.cat(parts, dim=-1).reshape(b, v, -1).cpu().numpy().astype(np.float32)


class QuantileConvFeatureExtractor:
    """Multi dilation 1D convolutions with training calibrated quantile PPV biases.

    Applies seeded 1D convolutions across kernel sizes `(3, 5, 7)` and dilations
    `(1, 2, 4)` directly on dense Timestral embeddings (on GPU when available),
    calibrating quantile thresholds strictly on training activations.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 64,
        kernel_sizes: tuple[int, ...] = (3, 5, 7),
        dilations: tuple[int, ...] = (1, 2, 4),
        quantiles: tuple[float, ...] = (0.25, 0.50, 0.75),
        seed: int = 42,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_sizes = kernel_sizes
        self.dilations = dilations
        self.quantiles = quantiles
        self.seed = seed

        rng = np.random.default_rng(seed)
        self.specs: list[tuple[int, int, Tensor]] = []
        for k in kernel_sizes:
            for d in dilations:
                scale = float(1.0 / np.sqrt(in_channels * k))
                w = (rng.standard_normal((out_channels, in_channels, k)).astype(np.float32) * scale).astype(np.float32)
                self.specs.append((k, d, torch.from_numpy(w)))
        self.biases_: list[Tensor] = []

    def _conv_activations(
        self,
        embeddings: Tensor,
        valid_mask: Tensor,
        k: int,
        d: int,
        w: Tensor,
    ) -> Tensor:
        eff_pad = (k - 1) * d // 2
        if eff_pad * 2 >= embeddings.shape[-1] * 2:
            d_use = 1
            eff_pad = k // 2
        else:
            d_use = d
        return F.conv1d(
            embeddings,
            w.to(device=embeddings.device, dtype=embeddings.dtype),
            padding=eff_pad,
            dilation=d_use,
        )

    @torch.inference_mode()
    def fit(self, embeddings: np.ndarray | Tensor, valid_mask: np.ndarray | Tensor, device: str | torch.device = "cpu") -> "QuantileConvFeatureExtractor":
        """Calibrate per channel quantile biases strictly from training embeddings."""
        emb = torch.as_tensor(embeddings, dtype=torch.float32, device=device)
        msk = torch.as_tensor(valid_mask, dtype=torch.bool, device=device)
        b, v, n, d_in = emb.shape
        x_seq = (emb * msk.unsqueeze(-1).to(emb.dtype)).reshape(b * v, n, d_in).transpose(1, 2)
        m_flat = msk.reshape(b * v, n)
        q_t = torch.tensor(self.quantiles, dtype=torch.float32, device=device)

        self.biases_ = []
        # Subsample up to 256 series for fast quantile calibration
        if x_seq.shape[0] > 256:
            idx = torch.linspace(0, x_seq.shape[0] - 1, 256, device=device).long()
            x_cal = x_seq[idx]
            m_cal = m_flat[idx]
        else:
            x_cal = x_seq
            m_cal = m_flat

        for k, dil, w in self.specs:
            y = self._conv_activations(x_cal, m_cal, k, dil, w)  # (R, C, N)
            # Flatten valid activations: (C, M)
            y_perm = y.permute(1, 0, 2)[:, m_cal]
            if y_perm.shape[1] == 0:
                b_q = torch.zeros((len(self.quantiles), self.out_channels), dtype=torch.float32)
            else:
                b_q = torch.quantile(y_perm, q_t, dim=1).detach().cpu()
            self.biases_.append(b_q)
        return self

    @torch.inference_mode()
    def transform(
        self,
        embeddings: np.ndarray | Tensor,
        valid_mask: np.ndarray | Tensor,
        device: str | torch.device = "cpu",
        batch_size: int = 128,
    ) -> np.ndarray:
        """Transform `(B, V, N, D)` embeddings into `(B, V, F)` quantile PPV + mean + max features."""
        if not self.biases_:
            raise RuntimeError("QuantileConvFeatureExtractor must be fitted before transform")
        emb = torch.as_tensor(embeddings, dtype=torch.float32)
        msk = torch.as_tensor(valid_mask, dtype=torch.bool)
        b, v, n, d_in = emb.shape
        out_chunks: list[np.ndarray] = []

        for start in range(0, b, max(1, batch_size)):
            end = min(b, start + max(1, batch_size))
            be = emb[start:end].to(device)
            bm = msk[start:end].to(device)
            bs = end - start
            x_seq = (be * bm.unsqueeze(-1).to(be.dtype)).reshape(bs * v, n, d_in).transpose(1, 2)
            m_flat = bm.reshape(bs * v, n)
            m_f = m_flat.to(be.dtype).unsqueeze(1)
            denom = m_f.sum(dim=-1).clamp_min(1.0)
            has_valid = m_flat.any(dim=-1, keepdim=True)

            parts: list[Tensor] = []
            for (k, dil, w), b_q_cpu in zip(self.specs, self.biases_):
                y = self._conv_activations(x_seq, m_flat, k, dil, w)
                b_q = b_q_cpu.to(device=device, dtype=y.dtype)
                for qi in range(b_q.shape[0]):
                    bias = b_q[qi].view(1, -1, 1)
                    ppv = ((y > bias).to(y.dtype) * m_f).sum(dim=-1) / denom
                    parts.append(ppv)
                mean_val = (y * m_f).sum(dim=-1) / denom
                y_masked = y.masked_fill(~m_flat.unsqueeze(1), float("-inf"))
                max_val = y_masked.max(dim=-1).values
                max_val = torch.where(has_valid, max_val, torch.zeros_like(max_val))
                parts.extend([mean_val, max_val])

            out_chunks.append(torch.cat(parts, dim=-1).reshape(bs, v, -1).cpu().numpy().astype(np.float32))
        return np.concatenate(out_chunks, axis=0)


class RawMultiScaleConvExtractor:
    """MiniROCKET style sparse multi dilation 1D convolutions on raw and diff signals.

    Runs entirely on PyTorch GPU/CPU with training calibrated quantile PPV biases
    so the transparent `hybrid` preset captures sharp sub patch local patterns in
    under a second across full UCR and UEA suites.
    """

    def __init__(
        self,
        n_kernels: int = 84,
        n_dilations: int = 10,
        quantiles: tuple[float, ...] = (0.20, 0.50, 0.80),
        seed: int = 42,
    ) -> None:
        self.n_kernels = n_kernels
        self.n_dilations = n_dilations
        self.quantiles = quantiles
        self.seed = seed

        # Classic length 9 sparse {-1, +2} MiniROCKET kernel family (84 unique triples)
        base_kernels: list[np.ndarray] = []
        for i in range(9):
            for j in range(i + 1, 9):
                for k in range(j + 1, 9):
                    w = np.full((9,), -1.0, dtype=np.float32)
                    w[i] = 2.0
                    w[j] = 2.0
                    w[k] = 2.0
                    base_kernels.append(w)
        rng = np.random.default_rng(seed)
        arr_k = np.stack(base_kernels, axis=0)
        if n_kernels < len(arr_k):
            pick = rng.choice(len(arr_k), size=n_kernels, replace=False)
            arr_k = arr_k[pick]
        self.kernel_weights = torch.from_numpy(arr_k).unsqueeze(1)  # (K, 1, 9)
        self.dilations_: list[int] = []
        self.biases_raw_: list[Tensor] = []
        self.biases_diff_: list[Tensor] = []

    def _standardize_and_diff(self, x: Tensor, m: Tensor) -> tuple[Tensor, Tensor]:
        m_f = m.to(x.dtype)
        cnt = m_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean = (x * m_f).sum(dim=-1, keepdim=True) / cnt
        var = (((x - mean) * m_f) ** 2).sum(dim=-1, keepdim=True) / cnt
        std = var.sqrt().clamp_min(1e-5)
        x_std = torch.where(m, (x - mean) / std, torch.zeros_like(x))
        diff = torch.zeros_like(x_std)
        diff[..., 1:] = x_std[..., 1:] - x_std[..., :-1]
        return x_std, diff

    def _choose_dilations(self, length: int) -> list[int]:
        max_exp = math.log2(max(1.0, (length - 1) / 8.0))
        exps = np.linspace(0.0, max_exp, self.n_dilations)
        dils = sorted({max(1, int(round(2.0 ** e))) for e in exps})
        return dils

    @torch.inference_mode()
    def fit(self, context: ArrayLike, observation_mask: ArrayLike | None = None, device: str | torch.device = "cpu") -> "RawMultiScaleConvExtractor":
        x = torch.as_tensor(context, dtype=torch.float32, device=device)
        if x.dim() == 2:
            x = x[:, None, :]
        m = torch.isfinite(x)
        if observation_mask is not None:
            m = m & torch.as_tensor(observation_mask, dtype=torch.bool, device=device).reshape(x.shape)
        x = torch.where(m, x, torch.zeros_like(x))
        b, v, t = x.shape
        self.dilations_ = self._choose_dilations(t)

        # Subsample up to 256 series for fast quantile calibration
        if b > 256:
            idx = torch.linspace(0, b - 1, 256, device=device).long()
            x_cal = x[idx]
            m_cal = m[idx]
        else:
            x_cal = x
            m_cal = m
        x_std, x_diff = self._standardize_and_diff(x_cal, m_cal)
        w = self.kernel_weights.to(device=device, dtype=torch.float32)
        q_t = torch.tensor(self.quantiles, dtype=torch.float32, device=device)

        self.biases_raw_ = []
        self.biases_diff_ = []
        for dil in self.dilations_:
            pad = 4 * dil
            xs_flat = x_std.reshape(-1, 1, t)
            xd_flat = x_diff.reshape(-1, 1, t)
            yr = F.conv1d(xs_flat, w, padding=pad, dilation=dil)  # (R, K, T)
            yd = F.conv1d(xd_flat, w, padding=pad, dilation=dil)
            # Sample across batch and time for each kernel channel
            br = torch.quantile(yr.permute(1, 0, 2).reshape(w.shape[0], -1), q_t, dim=1).detach().cpu()
            bd = torch.quantile(yd.permute(1, 0, 2).reshape(w.shape[0], -1), q_t, dim=1).detach().cpu()
            self.biases_raw_.append(br)
            self.biases_diff_.append(bd)
        return self

    @torch.inference_mode()
    def transform(
        self,
        context: ArrayLike,
        observation_mask: ArrayLike | None = None,
        device: str | torch.device = "cpu",
        batch_size: int = 128,
    ) -> np.ndarray:
        if not self.dilations_:
            raise RuntimeError("RawMultiScaleConvExtractor must be fitted before transform")
        x_all = torch.as_tensor(context, dtype=torch.float32)
        if x_all.dim() == 2:
            x_all = x_all[:, None, :]
        m_all = torch.isfinite(x_all)
        if observation_mask is not None:
            m_all = m_all & torch.as_tensor(observation_mask, dtype=torch.bool).reshape(x_all.shape)
        x_all = torch.where(m_all, x_all, torch.zeros_like(x_all))

        b, v, t = x_all.shape
        w = self.kernel_weights.to(device=device, dtype=torch.float32)
        chunks: list[np.ndarray] = []

        for start in range(0, b, max(1, batch_size)):
            end = min(b, start + max(1, batch_size))
            bx = x_all[start:end].to(device)
            bm = m_all[start:end].to(device)
            bs = end - start
            x_std, x_diff = self._standardize_and_diff(bx, bm)
            xs_flat = x_std.reshape(bs * v, 1, t)
            xd_flat = x_diff.reshape(bs * v, 1, t)
            parts: list[Tensor] = []

            for dil, br_cpu, bd_cpu in zip(self.dilations_, self.biases_raw_, self.biases_diff_):
                pad = 4 * dil
                yr = F.conv1d(xs_flat, w, padding=pad, dilation=dil)
                yd = F.conv1d(xd_flat, w, padding=pad, dilation=dil)
                br = br_cpu.to(device=device, dtype=yr.dtype)
                bd = bd_cpu.to(device=device, dtype=yd.dtype)
                for qi in range(br.shape[0]):
                    parts.append((yr > br[qi].view(1, -1, 1)).to(yr.dtype).mean(dim=-1))
                    parts.append((yd > bd[qi].view(1, -1, 1)).to(yd.dtype).mean(dim=-1))
                parts.append(yr.amax(dim=-1))
                parts.append(yd.amax(dim=-1))

            chunks.append(torch.cat(parts, dim=-1).reshape(bs, -1).cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)


import math  # noqa: E402


def _pool_patch_embeddings(embeddings: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Summarize `(B, V, N, D)` patch tokens with masked mean, max, std, and last valid."""
    b, v, n, _ = embeddings.shape
    mask_f = valid_mask[..., None].astype(np.float32)
    counts = np.maximum(mask_f.sum(axis=2), 1.0)
    has_valid = valid_mask.any(axis=2, keepdims=True)

    mean_pool = (embeddings * mask_f).sum(axis=2) / counts
    var_pool = (((embeddings - mean_pool[:, :, None, :]) ** 2) * mask_f).sum(axis=2) / counts
    std_pool = np.sqrt(np.maximum(var_pool, 0.0))

    masked_for_max = np.where(valid_mask[..., None], embeddings, -np.inf)
    max_pool = masked_for_max.max(axis=2)
    max_pool = np.where(has_valid, max_pool, 0.0)

    idx_grid = np.arange(n, dtype=np.int64)[None, None, :]
    last_idx = np.where(valid_mask, idx_grid, 0).max(axis=2)
    batch_idx = np.arange(b)[:, None]
    var_idx = np.arange(v)[None, :]
    last_pool = embeddings[batch_idx, var_idx, last_idx]
    last_pool = np.where(has_valid, last_pool, 0.0)

    return np.concatenate([mean_pool, max_pool, std_pool, last_pool], axis=-1).astype(np.float32)


class TimestralEncoder:
    """Extract frozen causal, bidirectional, or dense dual causal patch representations.

    Supports single or multi layer extraction, native `NaN` missing value masks,
    multivariate cross channel attention, shifted dense patching, and optional
    continuous float timestamps forwarded directly to Timestral's `SinCosRoPE`.
    """

    def __init__(
        self,
        model: TimestralModel,
        device: str | torch.device | None = None,
    ) -> None:
        self.model = model
        if device is not None:
            self.model.to(device)
        self.model.eval()
        self.config = model.config
        self._rand_conv: dict[tuple[int, int], RandomConvFeatureExtractor] = {}

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path = "mistralai/Timestral-5M",
        device: str | torch.device = "cpu",
        local_files_only: bool = False,
        **kwargs,
    ) -> "TimestralEncoder":
        """Load a pretrained Timestral checkpoint and wrap it as an encoder."""
        model = load_model(
            path_or_repo_id,
            device=device,
            local_files_only=local_files_only,
            **kwargs,
        )
        return cls(model=model, device=device)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def patch_size(self) -> int:
        return self.config.patch_size

    @property
    def d_model(self) -> int:
        return self.config.d_model

    @property
    def num_layers(self) -> int:
        return len(self.model.transformer.layers)

    def _get_random_conv(self, seed: int = 42, out_channels: int = 64) -> RandomConvFeatureExtractor:
        key = (seed, out_channels)
        if key not in self._rand_conv:
            self._rand_conv[key] = RandomConvFeatureExtractor(
                in_channels=self.d_model,
                out_channels=out_channels,
                seed=seed,
            )
        return self._rand_conv[key]

    def _prepare_inputs(
        self,
        context: ArrayLike,
        observation_mask: ArrayLike | None = None,
    ) -> tuple[Tensor, Tensor, int]:
        x = torch.as_tensor(context, dtype=torch.float32, device=self.device)
        if x.dim() == 1:
            x = x[None, None]
        elif x.dim() == 2:
            x = x[:, None]
        if x.dim() != 3:
            raise ValueError(f"Expected context shaped (T,), (B, T), or (B, V, T), got {tuple(x.shape)}")

        mask = torch.isfinite(x)
        if observation_mask is not None:
            user_mask = torch.as_tensor(observation_mask, dtype=torch.bool, device=self.device).reshape(x.shape)
            mask = mask & user_mask
        x = torch.where(mask, x, torch.zeros_like(x))

        pad_len = 0
        if x.shape[-1] % self.patch_size != 0:
            pad_len = self.patch_size - (x.shape[-1] % self.patch_size)
        x_pad, mask_pad = pad_to_patch(x, mask, self.patch_size)
        return x_pad, mask_pad, pad_len

    def _build_patch_positions(
        self,
        timestamps: ArrayLike | None,
        batch: int,
        variates: int,
        orig_len: int,
        pad_len: int,
        n_patches: int,
        obs_per_patch: Tensor,
        group_ids: Tensor,
    ) -> Tensor:
        r = batch * variates
        unique_ids, inverse = torch.unique(group_ids, return_inverse=True)
        first_obs = group_first_observed_patch(obs_per_patch, inverse, unique_ids.numel())[inverse]

        if timestamps is None:
            p = torch.arange(n_patches, device=self.device, dtype=torch.float32)
            return p[None, :] - first_obs[:, None].float()

        ts = torch.as_tensor(timestamps, dtype=torch.float64, device=self.device)
        if ts.dim() == 1:
            if ts.shape[0] != orig_len:
                raise ValueError(f"Expected timestamps length {orig_len}, got {ts.shape[0]}")
            ts = ts[None, :].expand(batch, -1)
        elif ts.dim() == 2:
            if ts.shape != (batch, orig_len):
                raise ValueError(f"Expected timestamps shaped ({batch}, {orig_len}), got {tuple(ts.shape)}")
        else:
            raise ValueError(f"Expected timestamps shaped (T,) or (B, T), got {tuple(ts.shape)}")

        if orig_len >= 2:
            diffs = ts[:, 1:] - ts[:, :-1]
            pos_diffs = diffs[diffs > 0]
            step = float(pos_diffs.median().item()) if pos_diffs.numel() > 0 else 1.0
        else:
            step = 1.0
        if step <= 0.0:
            step = 1.0

        if pad_len > 0:
            pad_offsets = torch.arange(pad_len, 0, -1, device=self.device, dtype=torch.float64)[None, :] * step
            pad_ts = ts[:, :1] - pad_offsets
            ts_pad = torch.cat([pad_ts, ts], dim=-1)
        else:
            ts_pad = ts

        patch_ts = ts_pad.unflatten(-1, (n_patches, self.patch_size)).mean(dim=-1) / (step * self.patch_size)
        patch_ts_r = patch_ts.repeat_interleave(variates, dim=0)
        row_idx = torch.arange(r, device=self.device)
        anchor = patch_ts_r[row_idx, first_obs]
        return (patch_ts_r - anchor[:, None]).to(torch.float32)

    def _resolve_layers(self, layers: Sequence[int] | str) -> tuple[list[int], int]:
        n_layers = self.num_layers
        if layers == "all":
            resolved = list(range(n_layers))
            return resolved, resolved[-1]
        resolved_set: list[int] = []
        for idx in layers:
            pos = idx if idx >= 0 else n_layers + idx
            if not (0 <= pos < n_layers):
                raise ValueError(f"Layer index {idx} out of range for model with {n_layers} layers")
            if pos not in resolved_set:
                resolved_set.append(pos)
        if not resolved_set:
            raise ValueError("layers must contain at least one layer index")
        return resolved_set, resolved_set[-1]

    @torch.inference_mode()
    def encode(
        self,
        context: ArrayLike,
        observation_mask: ArrayLike | None = None,
        bidirectional: bool = False,
        layers: Sequence[int] | str = (-1,),
        timestamps: ArrayLike | None = None,
        global_norm: bool = False,
    ) -> EncoderOutput:
        """Run the Timestral Transformer stack and return patch level hidden states."""
        x_pad, mask_pad, pad_len = self._prepare_inputs(context, observation_mask)
        b, v, t_pad = x_pad.shape
        orig_len = t_pad - pad_len
        r = b * v
        n_patches = t_pad // self.patch_size

        inputs = x_pad.reshape(r, t_pad)
        observed = mask_pad.reshape(r, t_pad)
        group_ids = torch.arange(b, device=self.device).repeat_interleave(v)

        if global_norm:
            loc_1, scale_1, is_binary = instance_norm_stats(
                inputs, observed, minimum_scale=self.config.minimum_scale
            )
            loc = loc_1.expand(r, t_pad)
            scale = scale_1.expand(r, t_pad)
            scaled = apply_affine_asinh_masked(inputs, loc, scale, observed, use_asinh=False)
            if self.config.use_asinh:
                squashed = scaled.float().asinh().to(scaled.dtype)
                scaled = torch.where(observed & ~is_binary, squashed, scaled)
        else:
            scaled, loc, scale = self.model.scale(inputs, observed)

        tokens = self.model.representation(scaled, observed)
        obs_per_patch = observed.unflatten(-1, (n_patches, self.patch_size)).any(dim=-1)
        key_valid = compute_enc_key_validity(obs_per_patch, self.config.attend_missing_patches)

        if bidirectional:
            eye = torch.eye(n_patches, dtype=torch.bool, device=self.device)
            time_mask = (key_valid[:, None, :].expand(r, n_patches, n_patches) | eye[None]).unsqueeze(1)
        else:
            time_mask = enc_causal_mask(key_valid).unsqueeze(1)

        variate_mask = build_two_stream_variate_mask(group_ids, key_valid, n_dec=0)
        positions = self._build_patch_positions(
            timestamps=timestamps,
            batch=b,
            variates=v,
            orig_len=orig_len,
            pad_len=pad_len,
            n_patches=n_patches,
            obs_per_patch=obs_per_patch,
            group_ids=group_ids,
        )

        requested, primary_layer = self._resolve_layers(layers)
        requested_set = set(requested)
        layer_outputs: dict[int, Tensor] = {}

        cos, sin = self.model.transformer.rope(tokens, positions)
        h = tokens
        final_idx = self.num_layers - 1
        for i, layer in enumerate(self.model.transformer.layers):
            h = layer(h, time_mask, variate_mask, cos, sin)
            if i in requested_set:
                out_h = self.model.transformer.out_norm(h) if i == final_idx else h
                layer_outputs[i] = out_h.reshape(b, v, n_patches, self.d_model)

        patch_valid = obs_per_patch.reshape(b, v, n_patches)
        return EncoderOutput(
            patch_embeddings=layer_outputs[primary_layer],
            layer_embeddings=layer_outputs,
            patch_valid_mask=patch_valid,
            loc=loc.reshape(b, v, t_pad),
            scale=scale.reshape(b, v, t_pad),
        )

    def _encode_shifted_single_dir(
        self,
        x_np: np.ndarray,
        m_np: np.ndarray,
        shifts: tuple[int, ...],
        bidirectional: bool,
        global_norm: bool,
        layers: Sequence[int],
        batch_size: int = 32,
    ) -> tuple[dict[int, Tensor], Tensor]:
        """Run batched multi offset left padded passes and interleave tokens chronologically."""
        b, v, t = x_np.shape
        ps = self.patch_size
        valid_shifts = tuple(s for s in shifts if 0 <= s < ps) or (0,)
        k = len(valid_shifts)

        max_needed = t + max(valid_shifts)
        t_pad = int(math.ceil(max_needed / ps) * ps)
        n_patches = t_pad // ps

        # Build chronological ordering of (shift_idx, patch_idx) by patch center coordinate
        slots: list[tuple[float, int, int]] = []
        for s_idx, s in enumerate(valid_shifts):
            for p_idx in range(n_patches):
                center = (p_idx + 0.5) * ps - s
                if 0.0 <= center <= float(t):
                    slots.append((center, s_idx, p_idx))
        if not slots:
            slots = [(0.0, 0, 0)]
        slots.sort(key=lambda item: (item[0], item[1]))
        s_order = torch.tensor([item[1] for item in slots], dtype=torch.long)
        p_order = torch.tensor([item[2] for item in slots], dtype=torch.long)

        layer_acc: dict[int, list[Tensor]] = {idx: [] for idx in layers}
        valid_acc: list[Tensor] = []

        step = max(1, batch_size // k)
        for start in range(0, b, step):
            end = min(b, start + step)
            bs = end - start
            bx = x_np[start:end]
            bm = m_np[start:end]

            packed_x = np.zeros((bs * k, v, t_pad), dtype=np.float32)
            packed_m = np.zeros((bs * k, v, t_pad), dtype=bool)
            for s_idx, s in enumerate(valid_shifts):
                packed_x[s_idx * bs : (s_idx + 1) * bs, :, s : s + t] = bx
                packed_m[s_idx * bs : (s_idx + 1) * bs, :, s : s + t] = bm

            enc = self.encode(
                packed_x,
                observation_mask=packed_m,
                bidirectional=bidirectional,
                layers=layers,
                global_norm=global_norm,
            )
            valid_k = enc.patch_valid_mask.reshape(k, bs, v, n_patches)
            valid_dense = valid_k[s_order, :, :, p_order].permute(1, 2, 0).detach().cpu()  # (bs, v, n_dense)
            valid_acc.append(valid_dense)

            for idx in layers:
                emb_k = enc.layer_embeddings[idx].reshape(k, bs, v, n_patches, self.d_model)
                emb_dense = emb_k[s_order, :, :, p_order, :].permute(1, 2, 0, 3).detach().cpu()  # (bs, v, n_dense, D)
                layer_acc[idx].append(emb_dense)

        return (
            {idx: torch.cat(chunks, dim=0) for idx, chunks in layer_acc.items()},
            torch.cat(valid_acc, dim=0),
        )

    def encode_dense(
        self,
        context: ArrayLike,
        observation_mask: ArrayLike | None = None,
        encoding_mode: Literal["dual_causal", "causal", "bidirectional"] = "dual_causal",
        shifts: tuple[int, ...] = (0, 8, 16, 24),
        min_series_len: int = 128,
        layers: Sequence[int] | str = (-1,),
        global_norm: bool | None = None,
        batch_size: int = 32,
    ) -> tuple[dict[int, Tensor], Tensor]:
        """Extract dense shifted Timestral embeddings (dual causal, causal, or bidirectional).

        In `dual_causal` mode, runs strictly in distribution causal encoding on both
        forward and time reversed sequences, keeping every layer inside Timestral's
        pretrained causal attention distribution and concatenating `[h_fwd, h_bwd]`.
        """
        if encoding_mode not in ("dual_causal", "causal", "bidirectional"):
            raise ValueError(f"Unknown encoding_mode: {encoding_mode!r}")

        x_np = np.asarray(context, dtype=np.float32)
        if x_np.ndim == 1:
            x_np = x_np[None, None, :]
        elif x_np.ndim == 2:
            x_np = x_np[:, None, :]
        m_np = np.isfinite(x_np)
        if observation_mask is not None:
            m_np = m_np & np.asarray(observation_mask, dtype=bool).reshape(x_np.shape)
        x_np = np.where(m_np, x_np, 0.0).astype(np.float32)

        x_np, m_np = _upsample_short_series(x_np, m_np, min_len=min_series_len)
        resolved_layers, _ = self._resolve_layers(layers)

        if encoding_mode == "bidirectional":
            use_gn = True if global_norm is None else global_norm
            return self._encode_shifted_single_dir(
                x_np, m_np, shifts=shifts, bidirectional=True, global_norm=use_gn,
                layers=resolved_layers, batch_size=batch_size,
            )

        use_gn = False if global_norm is None else global_norm
        fwd_layers, fwd_valid = self._encode_shifted_single_dir(
            x_np, m_np, shifts=shifts, bidirectional=False, global_norm=use_gn,
            layers=resolved_layers, batch_size=batch_size,
        )
        if encoding_mode == "causal":
            return fwd_layers, fwd_valid

        # Reverse along time, encode causally in distribution, flip token sequence back
        x_rev = np.ascontiguousarray(x_np[:, :, ::-1])
        m_rev = np.ascontiguousarray(m_np[:, :, ::-1])
        bwd_layers, bwd_valid = self._encode_shifted_single_dir(
            x_rev, m_rev, shifts=shifts, bidirectional=False, global_norm=use_gn,
            layers=resolved_layers, batch_size=batch_size,
        )
        combined_valid = fwd_valid | torch.flip(bwd_valid, dims=[2])
        dual_layers = {
            idx: torch.cat([fwd_layers[idx], torch.flip(bwd_layers[idx], dims=[2])], dim=-1)
            for idx in resolved_layers
        }
        return dual_layers, combined_valid

    def _combined_layer_indices(self) -> list[int]:
        if self.num_layers == 1:
            return [0]
        if self.num_layers == 2:
            return [0, 1]
        return [self.num_layers // 2, self.num_layers - 1]

    def extract_dense_views(
        self,
        context: ArrayLike,
        observation_mask: ArrayLike | None = None,
        encoding_mode: Literal["dual_causal", "causal", "bidirectional"] = "dual_causal",
        shifts: tuple[int, ...] = (0, 8, 16, 24),
        min_series_len: int = 128,
        batch_size: int = 32,
        global_norm: bool | None = None,
    ) -> tuple[dict[str, Tensor], Tensor]:
        """Return dense sequence tensors for `last` and `combined` views plus valid mask."""
        comb_layers = self._combined_layer_indices()
        final_idx = self.num_layers - 1
        layer_dict, valid = self.encode_dense(
            context=context,
            observation_mask=observation_mask,
            encoding_mode=encoding_mode,
            shifts=shifts,
            min_series_len=min_series_len,
            layers=comb_layers,
            global_norm=global_norm,
            batch_size=batch_size,
        )
        last_seq = layer_dict[final_idx]
        if len(comb_layers) == 1:
            return {"last": last_seq, "combined": last_seq}, valid
        early_seq = layer_dict[comb_layers[0]]
        return {"last": last_seq, "combined": torch.cat([early_seq, last_seq], dim=-1)}, valid

    def extract_feature_views(
        self,
        context: ArrayLike,
        observation_mask: ArrayLike | None = None,
        bidirectional: bool = True,
        use_random_conv: bool = True,
        batch_size: int = 32,
        timestamps: ArrayLike | None = None,
        global_norm: bool = True,
        random_conv_channels: int = 64,
        seed: int = 42,
    ) -> dict[str, np.ndarray]:
        """Extract v0.1 style pooled `last` and `combined` feature views in one pass."""
        x_np = np.asarray(context, dtype=np.float32)
        if x_np.ndim == 1:
            x_np = x_np[None, None]
        elif x_np.ndim == 2:
            x_np = x_np[:, None]
        n_series = x_np.shape[0]

        mask_np = np.asarray(observation_mask, dtype=bool).reshape(x_np.shape) if observation_mask is not None else None
        ts_np = np.asarray(timestamps, dtype=np.float64) if timestamps is not None else None
        if ts_np is not None and ts_np.ndim == 1:
            ts_np = np.broadcast_to(ts_np[None, :], (n_series, ts_np.shape[0]))

        comb_layers = self._combined_layer_indices()
        final_idx = self.num_layers - 1
        rand_conv = self._get_random_conv(seed=seed, out_channels=random_conv_channels) if use_random_conv else None

        last_chunks: list[np.ndarray] = []
        comb_chunks: list[np.ndarray] = []

        for start in range(0, n_series, max(1, batch_size)):
            end = min(n_series, start + max(1, batch_size))
            batch_x = x_np[start:end]
            batch_m = mask_np[start:end] if mask_np is not None else None
            batch_ts = ts_np[start:end] if ts_np is not None else None

            enc = self.encode(
                batch_x,
                observation_mask=batch_m,
                bidirectional=bidirectional,
                layers=comb_layers,
                timestamps=batch_ts,
                global_norm=global_norm,
            )
            valid = enc.patch_valid_mask.detach().cpu().numpy()
            last_emb = enc.layer_embeddings[final_idx].detach().cpu().numpy().astype(np.float32)

            last_parts = [_pool_patch_embeddings(last_emb, valid)]
            if rand_conv is not None:
                last_parts.append(rand_conv.transform(last_emb, valid))
            last_feat = np.concatenate(last_parts, axis=-1).reshape(end - start, -1)
            last_chunks.append(last_feat)

            if len(comb_layers) == 1:
                comb_chunks.append(last_feat)
            else:
                early_emb = enc.layer_embeddings[comb_layers[0]].detach().cpu().numpy().astype(np.float32)
                early_parts = [_pool_patch_embeddings(early_emb, valid)]
                if rand_conv is not None:
                    early_parts.append(rand_conv.transform(early_emb, valid))
                early_feat = np.concatenate(early_parts, axis=-1).reshape(end - start, -1)
                comb_chunks.append(np.concatenate([early_feat, last_feat], axis=-1))

        return {
            "last": np.concatenate(last_chunks, axis=0).astype(np.float32),
            "combined": np.concatenate(comb_chunks, axis=0).astype(np.float32),
        }

    def extract_features(
        self,
        context: ArrayLike,
        observation_mask: ArrayLike | None = None,
        bidirectional: bool = True,
        layer_mode: str = "combined",
        use_random_conv: bool = True,
        batch_size: int = 32,
        timestamps: ArrayLike | None = None,
        global_norm: bool = True,
    ) -> np.ndarray:
        """Extract a `(B, F)` float32 feature matrix for downstream linear or Ridge heads."""
        if layer_mode not in ("last", "combined"):
            raise ValueError(f"layer_mode must be 'last' or 'combined', got {layer_mode!r}")
        views = self.extract_feature_views(
            context=context,
            observation_mask=observation_mask,
            bidirectional=bidirectional,
            use_random_conv=use_random_conv,
            batch_size=batch_size,
            timestamps=timestamps,
            global_norm=global_norm,
        )
        return views[layer_mode]
