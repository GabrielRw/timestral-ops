"""Zero shot probabilistic imputation via bidirectional Timestral quantile fusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from timestral.forecaster import ArrayLike, TimestralForecaster


@dataclass(frozen=True)
class MissingBlock:
    """Metadata describing one imputed contiguous missing span."""

    series_idx: int
    variate_idx: int
    start: int
    end: int
    strategy: Literal["bidirectional", "forward", "backward", "fallback"]


@dataclass(frozen=True)
class ImputationResult:
    """Probabilistic imputation output matching the input rank.

    Attributes:
        filled_median: Array matching input shape with observed entries untouched and
            missing entries replaced by the median (P50) estimate.
        quantiles: Array shaped `(*input_shape, Q)` containing monotone quantiles;
            observed entries carry the exact observed value across all Q levels.
        quantile_levels: Tuple of Q probability levels in ascending order.
        imputed_mask: Boolean array matching input shape, True where imputed.
        blocks: List of `MissingBlock` descriptors processed.
    """

    filled_median: np.ndarray
    quantiles: np.ndarray
    quantile_levels: tuple[float, ...]
    imputed_mask: np.ndarray
    blocks: list[MissingBlock]


def _find_contiguous_gaps(missing_mask: np.ndarray) -> list[tuple[int, int]]:
    """Return `[start, end)` intervals for True runs in a 1D boolean array."""
    gaps: list[tuple[int, int]] = []
    n = len(missing_mask)
    i = 0
    while i < n:
        if missing_mask[i]:
            start = i
            while i < n and missing_mask[i]:
                i += 1
            gaps.append((start, i))
        else:
            i += 1
    return gaps


def _nearest_quantile_index(levels: tuple[float, ...], target: float) -> int:
    return int(np.argmin([abs(lv - target) for lv in levels]))


def _fuse_bidirectional_quantiles(
    q_fwd: np.ndarray,
    q_bwd: np.ndarray,
    levels: tuple[float, ...],
) -> np.ndarray:
    """Fuse forward and reversed backward quantile forecasts `(H, Q)` smoothly."""
    h, _ = q_fwd.shape
    idx_10 = _nearest_quantile_index(levels, 0.1)
    idx_90 = _nearest_quantile_index(levels, 0.9)

    steps = np.arange(h, dtype=np.float64)
    w_left = 0.5 * (1.0 + np.cos(np.pi * (steps + 0.5) / h))
    w_right = 1.0 - w_left

    width_fwd = np.maximum(q_fwd[:, idx_90] - q_fwd[:, idx_10], 1e-4)
    width_bwd = np.maximum(q_bwd[:, idx_90] - q_bwd[:, idx_10], 1e-4)
    p_left = 1.0 / width_fwd
    p_right = 1.0 / width_bwd

    num_left = w_left * p_left
    num_right = w_right * p_right
    alpha_left = (num_left / np.maximum(num_left + num_right, 1e-12))[:, None]

    fused = alpha_left * q_fwd + (1.0 - alpha_left) * q_bwd
    return np.sort(fused, axis=-1)


def _fallback_fill_gap(values: np.ndarray, start: int, end: int) -> np.ndarray:
    """Simple boundary fallback when neither side has enough context steps."""
    n = len(values)
    gap_len = end - start
    has_left = start > 0 and np.isfinite(values[start - 1])
    has_right = end < n and np.isfinite(values[end])
    if has_left and has_right:
        return np.linspace(values[start - 1], values[end], gap_len + 2, dtype=np.float64)[1:-1]
    if has_left:
        return np.full(gap_len, values[start - 1], dtype=np.float64)
    if has_right:
        return np.full(gap_len, values[end], dtype=np.float64)
    finite = values[np.isfinite(values)]
    fill_val = float(np.median(finite)) if len(finite) else 0.0
    return np.full(gap_len, fill_val, dtype=np.float64)


class TimestralImputer:
    """Zero shot probabilistic gap imputer using bidirectional Timestral fusion.

    Runs native Timestral forecasts forward from the left side of each missing
    block and backward from the reversed right side, preserving real `NaN` values
    in context rather than linearly pre filling them. Blends both quantile fans
    using cosine boundary weights combined with inverse interval sharpness.
    """

    def __init__(self, forecaster: TimestralForecaster) -> None:
        self.forecaster = forecaster
        self.quantile_levels = tuple(forecaster.quantile_levels)
        self.median_index = forecaster.median_index

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path = "mistralai/Timestral-5M",
        device: str = "cpu",
        local_files_only: bool = False,
        **kwargs,
    ) -> "TimestralImputer":
        """Load a pretrained Timestral checkpoint and wrap it as an imputer."""
        forecaster = TimestralForecaster.from_pretrained(
            path_or_repo_id=path_or_repo_id,
            device=device,
            local_files_only=local_files_only,
            **kwargs,
        )
        return cls(forecaster=forecaster)

    def impute(
        self,
        series: ArrayLike,
        observation_mask: ArrayLike | None = None,
        known_covariates: ArrayLike | None = None,
        min_context_steps: int = 8,
        symmetric_averaging: bool = True,
        clip_nonnegative: bool = False,
        direction: Literal["bidirectional", "forward", "backward"] = "bidirectional",
    ) -> ImputationResult:
        """Impute missing values marked by `NaN` or `observation_mask=False`."""
        if direction not in ("bidirectional", "forward", "backward"):
            raise ValueError(
                f"direction must be 'bidirectional', 'forward', or 'backward', got {direction!r}"
            )

        raw = np.asarray(series, dtype=np.float64)
        orig_shape = raw.shape
        if raw.ndim == 1:
            x = raw[None, None, :].copy()
        elif raw.ndim == 2:
            x = raw[:, None, :].copy()
        elif raw.ndim == 3:
            x = raw.copy()
        else:
            raise ValueError(f"Expected series shaped (T,), (B, T), or (B, V, T), got {orig_shape}")

        b, v, t = x.shape
        obs = np.isfinite(x)
        if observation_mask is not None:
            user_mask = np.asarray(observation_mask, dtype=bool).reshape(x.shape)
            obs = obs & user_mask
        # Enforce NaN strictly on unobserved positions so Timestral sees genuine gaps
        x[~obs] = np.nan

        cov_arr: np.ndarray | None = None
        if known_covariates is not None:
            cov_arr = np.asarray(known_covariates, dtype=np.float32)
            if cov_arr.ndim == 2:
                cov_arr = cov_arr[None, :, :]
            if cov_arr.ndim != 3 or cov_arr.shape[0] != b or cov_arr.shape[-1] != t:
                raise ValueError(
                    f"known_covariates must be (B={b}, C, T={t}) or (C, T={t}), got {cov_arr.shape}"
                )

        n_q = len(self.quantile_levels)
        filled_median = x.copy()
        quantiles = np.empty((b, v, t, n_q), dtype=np.float64)
        for q_i in range(n_q):
            quantiles[..., q_i] = x

        imputed_mask = ~obs
        blocks: list[MissingBlock] = []

        for bi in range(b):
            for vi in range(v):
                gaps = _find_contiguous_gaps(imputed_mask[bi, vi])
                for start, end in gaps:
                    gap_len = end - start
                    can_fwd = direction in ("bidirectional", "forward") and start >= min_context_steps
                    can_bwd = direction in ("bidirectional", "backward") and (t - end) >= min_context_steps

                    # Ensure at least one genuine observation exists on each usable side
                    if can_fwd and not np.any(obs[bi, vi, :start]):
                        can_fwd = False
                    if can_bwd and not np.any(obs[bi, vi, end:]):
                        can_bwd = False

                    q_fwd: np.ndarray | None = None
                    q_bwd: np.ndarray | None = None

                    if can_fwd:
                        left_ctx = x[bi : bi + 1, :, :start].astype(np.float32)
                        fwd_cov = cov_arr[bi : bi + 1, :, :end] if cov_arr is not None else None
                        fc_fwd = self.forecaster.forecast(
                            context=left_ctx,
                            prediction_length=gap_len,
                            known_covariates=fwd_cov,
                            symmetric_averaging=symmetric_averaging,
                            clip_nonnegative=clip_nonnegative,
                        )
                        q_fwd = fc_fwd.quantiles[0, vi].detach().cpu().numpy().astype(np.float64)

                    if can_bwd:
                        right_ctx = x[bi : bi + 1, :, end:][..., ::-1].copy().astype(np.float32)
                        bwd_cov = (
                            cov_arr[bi : bi + 1, :, start:][..., ::-1].copy()
                            if cov_arr is not None
                            else None
                        )
                        fc_bwd = self.forecaster.forecast(
                            context=right_ctx,
                            prediction_length=gap_len,
                            known_covariates=bwd_cov,
                            symmetric_averaging=symmetric_averaging,
                            clip_nonnegative=clip_nonnegative,
                        )
                        q_bwd_rev = fc_bwd.quantiles[0, vi].detach().cpu().numpy().astype(np.float64)
                        q_bwd = q_bwd_rev[::-1].copy()

                    if q_fwd is not None and q_bwd is not None:
                        q_fused = _fuse_bidirectional_quantiles(q_fwd, q_bwd, self.quantile_levels)
                        strategy: Literal["bidirectional", "forward", "backward", "fallback"] = "bidirectional"
                    elif q_fwd is not None:
                        q_fused = np.sort(q_fwd, axis=-1)
                        strategy = "forward"
                    elif q_bwd is not None:
                        q_fused = np.sort(q_bwd, axis=-1)
                        strategy = "backward"
                    else:
                        fill_vals = _fallback_fill_gap(x[bi, vi], start, end)
                        q_fused = np.repeat(fill_vals[:, None], n_q, axis=1)
                        strategy = "fallback"

                    quantiles[bi, vi, start:end, :] = q_fused
                    filled_median[bi, vi, start:end] = q_fused[:, self.median_index]
                    blocks.append(
                        MissingBlock(
                            series_idx=bi,
                            variate_idx=vi,
                            start=start,
                            end=end,
                            strategy=strategy,
                        )
                    )

        # Reshape back to original caller rank
        out_median = filled_median.reshape(orig_shape).astype(np.float32)
        out_quantiles = quantiles.reshape((*orig_shape, n_q)).astype(np.float32)
        out_mask = imputed_mask.reshape(orig_shape)
        return ImputationResult(
            filled_median=out_median,
            quantiles=out_quantiles,
            quantile_levels=self.quantile_levels,
            imputed_mask=out_mask,
            blocks=blocks,
        )
