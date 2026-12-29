"""Unit and integration tests for LOORidgeClassifier and TimestralClassifier."""

from __future__ import annotations

import numpy as np
import pytest

from timestral_ops.classifier import (
    LOOKernelRidgeClassifier,
    LOORidgeClassifier,
    TimestralClassifier,
)
from timestral_ops.encoder import TimestralEncoder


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


def _brute_force_loo_kernel_residuals(k_mat: np.ndarray, y_onehot: np.ndarray, alpha: float) -> np.ndarray:
    """Solve Leave One Out Kernel Ridge with unpenalized intercept explicitly per sample."""
    n = k_mat.shape[0]
    c_out = y_onehot.shape[1]
    res = np.zeros((n, c_out), dtype=np.float64)
    for i in range(n):
        keep = np.arange(n) != i
        k_sub = k_mat[np.ix_(keep, keep)]
        y_sub = y_onehot[keep]
        m = k_sub.shape[0]
        aug = np.zeros((m + 1, m + 1), dtype=np.float64)
        aug[:m, :m] = k_sub + alpha * np.eye(m, dtype=np.float64)
        aug[:m, m] = 1.0
        aug[m, :m] = 1.0
        rhs = np.zeros((m + 1, c_out), dtype=np.float64)
        rhs[:m, :] = y_sub
        sol = np.linalg.solve(aug, rhs)
        dual_c = sol[:m, :]
        bias = sol[m, :]
        pred_i = k_mat[i, keep] @ dual_c + bias
        res[i] = y_onehot[i] - pred_i
    return res


def test_exact_loo_kernel_ridge_matches_brute_force() -> None:
    rng = np.random.default_rng(7)
    n, d, c = 24, 10, 3
    x = rng.standard_normal((n, d))
    y = np.array([i % c for i in range(n)])
    alpha = 0.75

    clf = LOOKernelRidgeClassifier(alphas=[alpha], gamma_multipliers=(1.0,), scoring="mse")
    clf.fit(x, y, kernels=("rbf",))

    assert clf.z_train_ is not None and clf.best_gamma_ is not None and clf.loo_residuals_ is not None
    k_mat = clf._build_kernel(clf.z_train_, clf.z_train_, "rbf", clf.best_gamma_)
    y_oh = np.eye(c)[y]
    expected_res = _brute_force_loo_kernel_residuals(k_mat, y_oh, alpha)
    assert float(np.max(np.abs(clf.loo_residuals_ - expected_res))) < 1e-6


def test_timestral_classifier_auto_mode_with_nans(encoder: TimestralEncoder) -> None:
    x_train, y_train = _make_multiclass_waves(n_per_class=8, length=128, seed=1)
    x_test, y_test = _make_multiclass_waves(n_per_class=6, length=128, seed=2)

    # Inject realistic NaN dropouts into both train and test splits
    x_train[0, 30:46] = np.nan
    x_test[1, 60:78] = np.nan

    clf_pure = TimestralClassifier(
        encoder=encoder,
        representation_mode="auto",
        encoding_mode="dual_causal",
        shifts=(0, 8, 16, 24),
        feature_preset="pure",
        head="auto",
    )
    res_pure = clf_pure.classify(x_train, y_train, x_test)
    assert res_pure.probabilities.shape == (len(y_test), 3)
    assert np.allclose(res_pure.probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert ":" in res_pure.selected_mode
    assert float(np.mean(res_pure.predictions == y_test)) >= 0.94

    clf_hyb = TimestralClassifier(
        encoder=encoder,
        representation_mode="last",
        encoding_mode="dual_causal",
        shifts=(0, 16),
        feature_preset="hybrid",
        head="auto",
    )
    res_hyb = clf_hyb.classify(x_train, y_train, x_test)
    assert float(np.mean(res_hyb.predictions == y_test)) >= 0.94
