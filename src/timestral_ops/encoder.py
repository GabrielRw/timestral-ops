"""Frozen patch representation extractor for Mistral Timestral."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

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
            # Xavier style variance scaling with sparse channel mixing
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
        # Zero out invalid patches prior to convolution
        x_t = x_t * mask_t.unsqueeze(-1).to(x_t.dtype)
        x_seq = x_t.transpose(1, 2)  # (R, D, N)

        mask_f = mask_t.to(x_t.dtype).unsqueeze(1)  # (R, 1, N)
        denom = mask_f.sum(dim=-1).clamp_min(1.0)  # (R, 1)
        has_valid = mask_t.any(dim=-1, keepdim=True)  # (R, 1)

        parts: list[Tensor] = []
        with torch.no_grad():
            for w_np, b_np, k in zip(self.weights, self.biases, self.kernel_sizes):
                w = torch.from_numpy(w_np)
                bias = torch.from_numpy(b_np)
                pad = k // 2
                y = torch.nn.functional.conv1d(x_seq, w, bias=bias, padding=pad)
                # PPV, mean, and max over valid patch positions only
                ppv = ((y > 0.0).to(y.dtype) * mask_f).sum(dim=-1) / denom
                mean_val = (y * mask_f).sum(dim=-1) / denom
                y_masked = y.masked_fill(~mask_t.unsqueeze(1), float("-inf"))
                max_val = y_masked.max(dim=-1).values
                max_val = torch.where(has_valid, max_val, torch.zeros_like(max_val))
                parts.extend([ppv, mean_val, max_val])

        feats = torch.cat(parts, dim=-1).reshape(b, v, -1).cpu().numpy().astype(np.float32)
        return feats


def _pool_patch_embeddings(embeddings: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Summarize `(B, V, N, D)` patch tokens with masked mean, max, std, and last valid."""
    b, v, n, d = embeddings.shape
    mask_f = valid_mask[..., None].astype(np.float32)
    counts = np.maximum(mask_f.sum(axis=2), 1.0)
    has_valid = valid_mask.any(axis=2, keepdims=True)

    mean_pool = (embeddings * mask_f).sum(axis=2) / counts
    var_pool = (((embeddings - mean_pool[:, :, None, :]) ** 2) * mask_f).sum(axis=2) / counts
    std_pool = np.sqrt(np.maximum(var_pool, 0.0))

    masked_for_max = np.where(valid_mask[..., None], embeddings, -np.inf)
    max_pool = masked_for_max.max(axis=2)
    max_pool = np.where(has_valid, max_pool, 0.0)

    # Index of the final valid patch along axis 2
    idx_grid = np.arange(n, dtype=np.int64)[None, None, :]
    last_idx = np.where(valid_mask, idx_grid, 0).max(axis=2)
    batch_idx = np.arange(b)[:, None]
    var_idx = np.arange(v)[None, :]
    last_pool = embeddings[batch_idx, var_idx, last_idx]
    last_pool = np.where(has_valid, last_pool, 0.0)

    return np.concatenate([mean_pool, max_pool, std_pool, last_pool], axis=-1).astype(np.float32)


class TimestralEncoder:
    """Extract frozen causal or bidirectional patch representations from Timestral.

    Supports single or multi layer extraction, native `NaN` missing value masks,
    multivariate cross channel attention, and optional continuous float timestamps
    forwarded directly to Timestral's `SinCosRoPE` layer.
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

        # Convert raw timestamps into patch scaled continuous positions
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
        """Run the Timestral Transformer stack and return patch level hidden states.

        Note: the final Transformer layer output passes through `out_norm`, while
        intermediate layer outputs are captured straight after their residual block.
        """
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

    def _combined_layer_indices(self) -> list[int]:
        if self.num_layers == 1:
            return [0]
        if self.num_layers == 2:
            return [0, 1]
        mid = self.num_layers // 2
        return [mid, self.num_layers - 1]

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
        """Extract both `last` and `combined` pooled feature views in one forward pass."""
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
                # Average selected layers before pooling, then keep final layer features too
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
