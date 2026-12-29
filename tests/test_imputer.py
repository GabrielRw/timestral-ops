"""Unit and integration tests for TimestralImputer."""

from __future__ import annotations

import numpy as np
import pytest

from timestral_ops.imputer import TimestralImputer


@pytest.fixture(scope="module")
def imputer() -> TimestralImputer:
    return TimestralImputer.from_pretrained(
        "mistralai/Timestral-5M",
        device="cpu",
        local_files_only=True,
    )


def test_interior_gap_beats_linear_and_preserves_observed(imputer: TimestralImputer) -> None:
    t = np.arange(256, dtype=np.float32)
    clean = np.sin(2.0 * np.pi * t / 32.0) + 0.3 * np.cos(2.0 * np.pi * t / 16.0)
    masked = clean.copy()
    masked[112:144] = np.nan

    res = imputer.impute(masked, direction="bidirectional")
    assert res.filled_median.shape == clean.shape
    assert res.quantiles.shape == (256, len(imputer.quantile_levels))
    assert len(res.blocks) == 1
    assert res.blocks[0].strategy == "bidirectional"

    obs = np.isfinite(masked)
    # Observed values must stay bit identical
    assert np.array_equal(res.filled_median[obs], masked[obs])
    # Quantiles must remain monotonically non decreasing everywhere
    assert np.all(np.diff(res.quantiles, axis=-1) >= -1e-6)

    gap = ~obs
    lin = np.interp(np.arange(256)[gap], np.arange(256)[obs], masked[obs])
    mae_lin = float(np.mean(np.abs(clean[gap] - lin)))
    mae_bi = float(np.mean(np.abs(clean[gap] - res.filled_median[gap])))
    assert mae_bi < mae_lin


def test_leading_trailing_and_multigap_strategies(imputer: TimestralImputer) -> None:
    t = np.arange(200, dtype=np.float32)
    clean = np.sin(2.0 * np.pi * t / 24.0)
    masked = clean.copy()
    masked[0:12] = np.nan       # leading gap -> backward only
    masked[80:96] = np.nan      # interior gap -> bidirectional
    masked[188:200] = np.nan    # trailing gap -> forward only

    res = imputer.impute(masked, min_context_steps=8)
    strategies = [b.strategy for b in res.blocks]
    assert strategies == ["backward", "bidirectional", "forward"]
    assert np.all(np.isfinite(res.filled_median))
    assert np.all(np.diff(res.quantiles, axis=-1) >= -1e-6)


def test_multivariate_imputation(imputer: TimestralImputer) -> None:
    t = np.arange(160, dtype=np.float32)
    v0 = np.sin(2.0 * np.pi * t / 32.0)
    v1 = 0.8 * v0 + 0.2 * np.cos(2.0 * np.pi * t / 32.0)
    arr = np.stack([v0, v1], axis=0)[None, :, :]  # (1, 2, 160)
    masked = arr.copy()
    masked[0, 1, 64:84] = np.nan

    res = imputer.impute(masked)
    assert res.filled_median.shape == arr.shape
    assert res.quantiles.shape == (*arr.shape, len(imputer.quantile_levels))
    assert np.array_equal(res.filled_median[0, 0], arr[0, 0])
    assert np.all(np.isfinite(res.filled_median))


def test_csv_semicolon_detection_and_downsample(tmp_path) -> None:
    import sys
    from pathlib import Path

    bench_dir = Path(__file__).resolve().parent.parent / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    from imputation_benchmark import _detect_delimiter, _load_csv_series

    csv_file = tmp_path / "semicolon_sensor.csv"
    lines = ["Date;Time;Temperature"]
    for i in range(60):
        lines.append(f"01.09.2024;00:{i:02d}:00;{float(i)}")
    csv_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert _detect_delimiter(csv_file) == ";"
    arr = _load_csv_series(csv_file, column="Temperature", max_len=10, n_windows=2, downsample=3)
    assert arr.shape == (2, 10)
    # First 3 values (0, 1, 2) average to 1.0
    assert np.isclose(arr[0, 0], 1.0)
    assert np.isclose(arr[0, 1], 4.0)
