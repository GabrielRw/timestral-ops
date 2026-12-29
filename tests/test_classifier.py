"""Unit and integration tests for LOORidgeClassifier and TimestralClassifier."""

from __future__ import annotations

import numpy as np
import pytest

from timestral_icl.classifier import LOORidgeClassifier, TimestralClassifier
from timestral_icl.encoder import TimestralEncoder


def _brute_force_loo_residuals(z: np.ndarray, y_onehot: np.ndarray, alpha: float) -> np.ndarray:
    """Solve Leave One Out Ridge with unpenalized intercept explicitly per sample."""
    n, d = z.shape
    c = y_onehot.shape[1]
    res = np.zeros((n, c), dtype=np.float64)
    eye_d = np.eye(d, dtype=np.float64)
    for i in range(n):
        keep = np.arange(n) != i
        zk = z[keep]
        yk = y_onehot[keep]
        z_mean = zk.mean(axis=0)
        y_mean = yk.mean(axis=0)
        zc = zk - z_mean
        yc = yk - y_mean
        w = np.linalg.solve(zc.T @ zc + alpha * eye_d, zc.T @ yc)
        pred_i = (z[i] - z_mean) @ w + y_mean
        res[i] = y_onehot[i] - pred_i
    return res


def test_exact_loo_ridge_matches_brute_force() -> None:
    rng = np.random.default_rng(42)
    n, d, c = 28, 12, 3
    x = rng.standard_normal((n, d))
    y = np.array([i % c for i in range(n)])
    alpha = 12.5

    clf = LOORidgeClassifier(alphas=[alpha], scoring="mse")
    clf.fit(x, y)

    z = (x - clf.feature_mean_) / clf.feature_std_
    y_oh = np.eye(c)[y]
    expected_res = _brute_force_loo_residuals(z, y_oh, alpha)

    assert clf.loo_residuals_ is not None
    max_diff = float(np.max(np.abs(clf.loo_residuals_ - expected_res)))
    assert max_diff < 1e-6


def _make_multiclass_waves(n_per_class: int, length: int = 128, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float32)
    xs: list[np.ndarray] = []
    ys: list[str] = []
    for _ in range(n_per_class):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        noise = rng.normal(0.0, 0.08, size=length).astype(np.float32)
        xs.append(np.sin(2.0 * np.pi * t / 16.0 + phase) + noise)
        ys.append("high_freq")

        xs.append(np.sin(2.0 * np.pi * t / 64.0 + phase) + noise)
        ys.append("low_freq")

        sq = np.sign(np.sin(2.0 * np.pi * t / 32.0 + phase)).astype(np.float32)
        xs.append(sq + noise)
        ys.append("square")

    return np.stack(xs, axis=0), np.asarray(ys)


@pytest.fixture(scope="module")
def encoder() -> TimestralEncoder:
    return TimestralEncoder.from_pretrained(
        "mistralai/Timestral-5M",
        device="cpu",
        local_files_only=True,
    )


def test_timestral_classifier_auto_mode_with_nans(encoder: TimestralEncoder) -> None:
    x_train, y_train = _make_multiclass_waves(n_per_class=8, length=128, seed=1)
    x_test, y_test = _make_multiclass_waves(n_per_class=6, length=128, seed=2)

    # Inject realistic NaN dropouts into both train and test splits
    x_train[0, 30:46] = np.nan
    x_test[1, 60:78] = np.nan

    clf = TimestralClassifier(encoder=encoder, representation_mode="auto", bidirectional=True, use_random_conv=True)
    res = clf.classify(x_train, y_train, x_test)

    assert res.selected_mode in ("last", "combined")
    assert set(res.loo_scores.keys()) == {"last", "combined"}
    assert res.probabilities.shape == (len(y_test), 3)
    assert np.allclose(res.probabilities.sum(axis=1), 1.0, atol=1e-5)

    acc = float(np.mean(res.predictions == y_test))
    assert acc >= 0.90
