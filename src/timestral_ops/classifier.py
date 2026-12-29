"""Closed form Leave One Out Linear and Kernel Ridge classifiers on frozen Timestral."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import torch

from timestral.forecaster import ArrayLike
from timestral_ops.encoder import (
    QuantileConvFeatureExtractor,
    RawMultiScaleConvExtractor,
    TimestralEncoder,
    _pool_patch_embeddings,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.clip(exp_x.sum(axis=-1, keepdims=True), 1e-12, None)


def _l2_normalize_rows(z: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.maximum(norms, 1e-8)


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a2 = np.sum(a * a, axis=1, keepdims=True)
    b2 = np.sum(b * b, axis=1, keepdims=True).T
    return np.maximum(a2 + b2 - 2.0 * (a @ b.T), 0.0)


def _is_cuda_device(device: str | torch.device | None) -> bool:
    if device is None:
        return False
    return torch.device(device).type == "cuda" and torch.cuda.is_available()


def _gram_matmul(z: np.ndarray, device: str | torch.device | None = None) -> np.ndarray:
    """Compute symmetric Gram matrix `Z @ Z.T` on CUDA when available or CPU BLAS."""
    if _is_cuda_device(device):
        n, f = z.shape
        use_fp32 = (n * f) > 10_000_000
        dt = torch.float32 if use_fp32 else torch.float64
        with torch.inference_mode():
            zt = torch.as_tensor(z, dtype=dt, device=device)
            g = zt @ zt.t()
            return g.to(torch.float64).cpu().numpy()
    return z @ z.T


def _left_t_matmul(z: np.ndarray, dual: np.ndarray, device: str | torch.device | None = None) -> np.ndarray:
    """Compute `Z.T @ dual` on CUDA when available or CPU BLAS."""
    if _is_cuda_device(device):
        n, f = z.shape
        use_fp32 = (n * f) > 10_000_000
        dt = torch.float32 if use_fp32 else torch.float64
        with torch.inference_mode():
            zt = torch.as_tensor(z, dtype=dt, device=device)
            dt_t = torch.as_tensor(dual, dtype=dt, device=device)
            return (zt.t() @ dt_t).to(torch.float64).cpu().numpy()
    return z.T @ dual


def _symmetric_eigh(mat: np.ndarray, device: str | torch.device | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Eigendecompose a symmetric matrix on CUDA via `torch.linalg.eigh` or CPU NumPy."""
    sym = 0.5 * (mat + mat.T)
    if _is_cuda_device(device):
        with torch.inference_mode():
            mt = torch.as_tensor(sym, dtype=torch.float64, device=device)
            lam, q = torch.linalg.eigh(mt)
            return lam.cpu().numpy(), q.cpu().numpy()
    return np.linalg.eigh(sym)


@dataclass(frozen=True)
class ClassificationResult:
    """Output container returned by `TimestralClassifier.classify`."""

    predictions: np.ndarray
    probabilities: np.ndarray
    classes: np.ndarray
    selected_mode: str
    loo_scores: dict[str, dict[str, float]]


class LOORidgeClassifier:
    """Multi class Ridge classifier tuned by exact closed form Leave One Out error.

    Uses a single economy SVD of the standardized feature matrix to evaluate all
    regularization strengths analytically without any inner cross validation split.
    """

    def __init__(
        self,
        alphas: Sequence[float] | np.ndarray | None = None,
        scoring: Literal["accuracy", "mse"] = "accuracy",
        device: str | torch.device | None = None,
    ) -> None:
        if scoring not in ("accuracy", "mse"):
            raise ValueError(f"scoring must be 'accuracy' or 'mse', got {scoring!r}")
        self.alphas = np.logspace(-3, 5, 25) if alphas is None else np.asarray(alphas, dtype=np.float64)
        self.scoring = scoring
        self.device = device

        self.classes_: np.ndarray | None = None
        self.feature_mean_: np.ndarray | None = None
        self.feature_std_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None
        self.best_alpha_: float | None = None
        self.loo_accuracy_: float | None = None
        self.loo_mse_: float | None = None
        self.loo_residuals_: np.ndarray | None = None

    def _standardize(self, x: np.ndarray, fit: bool = False) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        x64 = np.nan_to_num(x64, nan=0.0, posinf=0.0, neginf=0.0)
        if fit:
            mean = x64.mean(axis=0)
            std = x64.std(axis=0)
            std = np.where(std < 1e-8, 1.0, std)
            self.feature_mean_ = mean
            self.feature_std_ = std
        assert self.feature_mean_ is not None and self.feature_std_ is not None
        return (x64 - self.feature_mean_) / self.feature_std_

    def fit(self, x: np.ndarray, y: ArrayLike) -> "LOORidgeClassifier":
        """Fit standardized Ridge weights choosing `alpha` via exact LOO error."""
        y_arr = np.asarray(y)
        if y_arr.ndim != 1:
            raise ValueError(f"Expected 1D label array, got shape {y_arr.shape}")

        z = self._standardize(x, fit=True)
        n_samples, n_features = z.shape
        if n_samples != y_arr.shape[0]:
            raise ValueError(f"Sample count mismatch: X has {n_samples}, y has {y_arr.shape[0]}")
        if n_samples < 2:
            raise ValueError("LOORidgeClassifier requires at least 2 training samples")

        classes, y_idx = np.unique(y_arr, return_inverse=True)
        n_classes = len(classes)
        y_onehot = np.zeros((n_samples, n_classes), dtype=np.float64)
        y_onehot[np.arange(n_samples), y_idx] = 1.0
        y_mean = y_onehot.mean(axis=0)
        y_centered = y_onehot - y_mean

        use_dual = n_features > n_samples
        if use_dual:
            # Exact dual Gram eigendecomposition avoids slow N x F SVD when F > N
            gram = _gram_matmul(z, self.device)
            s2, u = _symmetric_eigh(gram, self.device)
            s2 = np.maximum(s2, 0.0)
            s = None
            vt = None
        else:
            u, s, vt = np.linalg.svd(z, full_matrices=False)
            s2 = s * s

        u2 = u * u
        ut_y = u.T @ y_centered

        best_key: tuple[float, float] | None = None
        best_alpha = float(self.alphas[0])
        best_acc = -1.0
        best_mse = float("inf")
        best_residuals: np.ndarray | None = None

        for alpha in self.alphas:
            a = float(alpha)
            shrink = s2 / (s2 + a)
            h = (1.0 / n_samples) + (u2 @ shrink)
            denom = np.clip(1.0 - h, 1e-6, None)[:, None]

            y_hat_centered = u @ (shrink[:, None] * ut_y)
            residuals = (y_centered - y_hat_centered) / denom
            loo_mse = float(np.mean(residuals * residuals))
            loo_preds = y_onehot - residuals
            loo_acc = float(np.mean(np.argmax(loo_preds, axis=1) == y_idx))

            key = (-loo_acc, loo_mse) if self.scoring == "accuracy" else (loo_mse, -loo_acc)
            if best_key is None or key < best_key:
                best_key = key
                best_alpha = a
                best_acc = loo_acc
                best_mse = loo_mse
                best_residuals = residuals

        if use_dual:
            dual = u @ ((1.0 / (s2 + best_alpha))[:, None] * ut_y)
            self.coef_ = _left_t_matmul(z, dual, self.device)
        else:
            assert s is not None and vt is not None
            final_factors = s / (s2 + best_alpha)
            self.coef_ = vt.T @ (final_factors[:, None] * ut_y)
        self.intercept_ = y_mean
        self.classes_ = classes
        self.best_alpha_ = best_alpha
        self.loo_accuracy_ = best_acc
        self.loo_mse_ = best_mse
        self.loo_residuals_ = best_residuals
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        """Return unnormalized class scores shaped `(N, C)`."""
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("LOORidgeClassifier must be fitted before calling predict")
        z = self._standardize(x, fit=False)
        return z @ self.coef_ + self.intercept_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return softmax class probabilities shaped `(N, C)`."""
        return _softmax(self.decision_function(x))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict class labels shaped `(N,)`."""
        assert self.classes_ is not None
        return self.classes_[np.argmax(self.decision_function(x), axis=1)]


class LOOKernelRidgeClassifier:
    """Exact closed form Leave One Out Kernel Ridge classifier (Cosine and RBF kernels).

    Centers each candidate Gram matrix `K_c = C K C`, eigendecomposes it once, and
    evaluates exact Leave One Out errors for regularized least squares with an
    unpenalized intercept across both cosine and multi scale RBF kernels.
    Falls back cleanly to `LOORidgeClassifier` when `N > max_kernel_samples`.
    """

    def __init__(
        self,
        alphas: Sequence[float] | np.ndarray | None = None,
        gamma_multipliers: tuple[float, ...] = (0.25, 1.0, 4.0),
        scoring: Literal["accuracy", "mse"] = "accuracy",
        max_kernel_samples: int = 1500,
        device: str | torch.device | None = None,
    ) -> None:
        if scoring not in ("accuracy", "mse"):
            raise ValueError(f"scoring must be 'accuracy' or 'mse', got {scoring!r}")
        self.alphas = np.logspace(-4, 4, 21) if alphas is None else np.asarray(alphas, dtype=np.float64)
        self.gamma_multipliers = gamma_multipliers
        self.scoring = scoring
        self.max_kernel_samples = max_kernel_samples
        self.device = device

        self.classes_: np.ndarray | None = None
        self.feature_mean_: np.ndarray | None = None
        self.feature_std_: np.ndarray | None = None
        self.z_train_: np.ndarray | None = None
        self.dual_coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None
        self.best_kernel_: str | None = None
        self.best_gamma_: float | None = None
        self.best_alpha_: float | None = None
        self.loo_accuracy_: float | None = None
        self.loo_mse_: float | None = None
        self.loo_residuals_: np.ndarray | None = None
        self._linear_fallback: LOORidgeClassifier | None = None

    def _transform_inputs(self, x: np.ndarray, fit: bool = False) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        x64 = np.nan_to_num(x64, nan=0.0, posinf=0.0, neginf=0.0)
        if fit:
            mean = x64.mean(axis=0)
            std = x64.std(axis=0)
            std = np.where(std < 1e-8, 1.0, std)
            self.feature_mean_ = mean
            self.feature_std_ = std
        assert self.feature_mean_ is not None and self.feature_std_ is not None
        return _l2_normalize_rows((x64 - self.feature_mean_) / self.feature_std_)

    def _build_kernel(
        self,
        a: np.ndarray,
        b: np.ndarray,
        kernel: str,
        gamma: float | None,
        device: str | torch.device | None = None,
    ) -> np.ndarray:
        if kernel == "cosine":
            if a is b:
                return _gram_matmul(a, device)
            return a @ b.T
        assert gamma is not None
        if a is b and _is_cuda_device(device):
            g = _gram_matmul(a, device)
            diag = np.diag(g)[:, None]
            d2 = np.maximum(diag + diag.T - 2.0 * g, 0.0)
            return np.exp(-gamma * d2)
        return np.exp(-gamma * _sq_dists(a, b))

    def fit(self, x: np.ndarray, y: ArrayLike, kernels: Sequence[str] = ("cosine", "rbf")) -> "LOOKernelRidgeClassifier":
        """Fit exact LOO Kernel Ridge selecting `(kernel, gamma, alpha)` analytically."""
        y_arr = np.asarray(y)
        if y_arr.ndim != 1:
            raise ValueError(f"Expected 1D label array, got shape {y_arr.shape}")
        n_samples = len(y_arr)
        if n_samples != len(x):
            raise ValueError(f"Sample count mismatch: X has {len(x)}, y has {n_samples}")
        if n_samples < 2:
            raise ValueError("LOOKernelRidgeClassifier requires at least 2 training samples")

        if n_samples > self.max_kernel_samples:
            fb = LOORidgeClassifier(scoring=self.scoring, device=self.device)
            fb.fit(x, y_arr)
            self._linear_fallback = fb
            self.classes_ = fb.classes_
            self.best_kernel_ = "linear_fallback"
            self.best_alpha_ = fb.best_alpha_
            self.loo_accuracy_ = fb.loo_accuracy_
            self.loo_mse_ = fb.loo_mse_
            self.loo_residuals_ = fb.loo_residuals_
            return self

        self._linear_fallback = None
        z = self._transform_inputs(x, fit=True)
        classes, y_idx = np.unique(y_arr, return_inverse=True)
        y_onehot = np.zeros((n_samples, len(classes)), dtype=np.float64)
        y_onehot[np.arange(n_samples), y_idx] = 1.0
        y_mean = y_onehot.mean(axis=0)
        y_centered = y_onehot - y_mean

        candidates: list[tuple[str, float | None]] = []
        if "cosine" in kernels:
            candidates.append(("cosine", None))
        if "rbf" in kernels:
            g_tmp = _gram_matmul(z, self.device)
            diag_g = np.diag(g_tmp)[:, None]
            d2 = np.maximum(diag_g + diag_g.T - 2.0 * g_tmp, 0.0)
            upper = d2[np.triu_indices(n_samples, k=1)]
            pos = upper[upper > 1e-12]
            med_d2 = float(np.median(pos)) if len(pos) > 0 else 1.0
            for mult in self.gamma_multipliers:
                candidates.append(("rbf", float(mult / max(med_d2, 1e-8))))

        best_key: tuple[float, float] | None = None
        best_spec: tuple[str, float | None, float] = ("cosine", None, float(self.alphas[0]))
        best_acc = -1.0
        best_mse = float("inf")
        best_res: np.ndarray | None = None
        best_kc_eig: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        for k_name, gamma in candidates:
            k_mat = self._build_kernel(z, z, k_name, gamma, device=self.device)
            row_mean = k_mat.mean(axis=1, keepdims=True)
            col_mean = k_mat.mean(axis=0, keepdims=True)
            grand = float(k_mat.mean())
            k_centered = k_mat - row_mean - col_mean + grand
            lam, q = _symmetric_eigh(k_centered, self.device)
            # Drop the constant null eigenvector explicitly for exact intercept equivalence
            lam = np.maximum(lam, 0.0)
            q_valid = q[:, 1:]
            lam_valid = lam[1:]
            q2 = q_valid * q_valid
            qt_y = q_valid.T @ y_centered

            for alpha in self.alphas:
                a = float(alpha)
                shrink = lam_valid / (lam_valid + a)
                h = (1.0 / n_samples) + (q2 @ shrink)
                denom = np.clip(1.0 - h, 1e-6, None)[:, None]
                y_hat_c = q_valid @ (shrink[:, None] * qt_y)
                residuals = (y_centered - y_hat_c) / denom
                loo_mse = float(np.mean(residuals * residuals))
                loo_preds = y_onehot - residuals
                loo_acc = float(np.mean(np.argmax(loo_preds, axis=1) == y_idx))

                key = (-loo_acc, loo_mse) if self.scoring == "accuracy" else (loo_mse, -loo_acc)
                if best_key is None or key < best_key:
                    best_key = key
                    best_spec = (k_name, gamma, a)
                    best_acc = loo_acc
                    best_mse = loo_mse
                    best_res = residuals
                    best_kc_eig = (k_mat, q_valid, lam_valid)

        k_name, gamma, best_alpha = best_spec
        assert best_kc_eig is not None
        k_best, q_valid, lam_valid = best_kc_eig
        inv_lam = 1.0 / (lam_valid + best_alpha)
        dual_c = q_valid @ (inv_lam[:, None] * (q_valid.T @ y_centered))
        intercept = y_mean - (k_best @ dual_c).mean(axis=0)

        self.classes_ = classes
        self.z_train_ = z
        self.dual_coef_ = dual_c
        self.intercept_ = intercept
        self.best_kernel_ = k_name
        self.best_gamma_ = gamma
        self.best_alpha_ = best_alpha
        self.loo_accuracy_ = best_acc
        self.loo_mse_ = best_mse
        self.loo_residuals_ = best_res
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        """Return unnormalized class scores shaped `(N, C)`."""
        if self._linear_fallback is not None:
            return self._linear_fallback.decision_function(x)
        if self.z_train_ is None or self.dual_coef_ is None or self.intercept_ is None or self.best_kernel_ is None:
            raise RuntimeError("LOOKernelRidgeClassifier must be fitted before calling predict")
        z_test = self._transform_inputs(x, fit=False)
        k_test = self._build_kernel(z_test, self.z_train_, self.best_kernel_, self.best_gamma_)
        return k_test @ self.dual_coef_ + self.intercept_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return softmax class probabilities shaped `(N, C)`."""
        return _softmax(self.decision_function(x))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict class labels shaped `(N,)`."""
        assert self.classes_ is not None
        return self.classes_[np.argmax(self.decision_function(x), axis=1)]


def _fit_block_scaler(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x64 = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mean = x64.mean(axis=0)
    std = x64.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def _apply_block_scaler(arr: np.ndarray, mean: np.ndarray, std: np.ndarray, weight: float = 1.0) -> np.ndarray:
    x64 = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return (((x64 - mean) / std) * weight).astype(np.float32)


class TimestralClassifier:
    """Few shot time series classifier built on frozen Timestral representations.

    v0.2 defaults use strictly in distribution dual causal encoding with multi offset
    dense patching, GPU accelerated quantile PPV convolutions calibrated on training
    data only, and exact Leave One Out selection between Linear and Kernel Ridge.
    """

    def __init__(
        self,
        encoder: TimestralEncoder,
        representation_mode: Literal["auto", "last", "combined"] = "auto",
        encoding_mode: Literal["dual_causal", "bidirectional", "causal"] = "dual_causal",
        shifts: tuple[int, ...] = (0, 8, 16, 24),
        min_series_len: int = 128,
        feature_preset: Literal["pure", "hybrid"] = "pure",
        head: Literal["auto", "linear", "kernel"] = "auto",
        bidirectional: bool | None = None,
        use_random_conv: bool = True,
        batch_size: int = 32,
        scoring: Literal["accuracy", "mse"] = "accuracy",
        alphas: Sequence[float] | np.ndarray | None = None,
        global_norm: bool | None = None,
        seed: int = 42,
    ) -> None:
        if representation_mode not in ("auto", "last", "combined"):
            raise ValueError(f"representation_mode must be 'auto', 'last', or 'combined', got {representation_mode!r}")
        if feature_preset not in ("pure", "hybrid"):
            raise ValueError(f"feature_preset must be 'pure' or 'hybrid', got {feature_preset!r}")
        if head not in ("auto", "linear", "kernel"):
            raise ValueError(f"head must be 'auto', 'linear', or 'kernel', got {head!r}")

        # Keep explicit backward compatibility if caller passes legacy bidirectional=...
        if bidirectional is not None:
            encoding_mode = "bidirectional" if bidirectional else "causal"

        self.encoder = encoder
        self.representation_mode = representation_mode
        self.encoding_mode = encoding_mode
        self.shifts = shifts
        self.min_series_len = min_series_len
        self.feature_preset = feature_preset
        self.head = head
        self.use_random_conv = use_random_conv
        self.batch_size = batch_size
        self.scoring = scoring
        self.alphas = alphas
        self.global_norm = global_norm
        self.seed = seed

        self.head_: LOORidgeClassifier | LOOKernelRidgeClassifier | None = None
        self.selected_mode_: str | None = None
        self.loo_scores_: dict[str, dict[str, float]] = {}
        self._qconvs: dict[str, QuantileConvFeatureExtractor] = {}
        self._raw_conv: RawMultiScaleConvExtractor | None = None
        self._scalers: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path = "mistralai/Timestral-5M",
        device: str | None = None,
        local_files_only: bool = False,
        **kwargs,
    ) -> "TimestralClassifier":
        """Load a Timestral checkpoint and initialize a classifier."""
        enc_device = device or "cpu"
        encoder = TimestralEncoder.from_pretrained(
            path_or_repo_id=path_or_repo_id,
            device=enc_device,
            local_files_only=local_files_only,
        )
        return cls(encoder=encoder, **kwargs)

    @property
    def classes_(self) -> np.ndarray | None:
        return self.head_.classes_ if self.head_ is not None else None

    def _build_emb_features(
        self,
        view_name: str,
        seq_tensor,
        valid_mask,
        fit: bool,
    ) -> np.ndarray:
        seq_np = seq_tensor.numpy().astype(np.float32)
        val_np = valid_mask.numpy()
        b = seq_np.shape[0]
        parts = [_pool_patch_embeddings(seq_np, val_np).reshape(b, -1)]
        if self.use_random_conv:
            if fit:
                conv = QuantileConvFeatureExtractor(
                    in_channels=seq_np.shape[-1],
                    out_channels=48,
                    kernel_sizes=(3, 5, 7),
                    dilations=(1, 2, 4),
                    seed=self.seed,
                )
                conv.fit(seq_tensor, valid_mask, device=self.encoder.device)
                self._qconvs[view_name] = conv
            else:
                conv = self._qconvs[view_name]
            conv_feats = conv.transform(seq_tensor, valid_mask, device=self.encoder.device, batch_size=max(32, self.batch_size * 2))
            parts.append(conv_feats.reshape(b, -1))
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def _extract_candidate_matrices(
        self,
        x: ArrayLike,
        observation_mask: ArrayLike | None,
        fit: bool,
    ) -> dict[str, np.ndarray]:
        dense_views, valid = self.encoder.extract_dense_views(
            context=x,
            observation_mask=observation_mask,
            encoding_mode=self.encoding_mode,
            shifts=self.shifts,
            min_series_len=self.min_series_len,
            batch_size=self.batch_size,
            global_norm=self.global_norm,
        )

        base_names = ["last", "combined"] if self.representation_mode == "auto" else [self.representation_mode]
        matrices: dict[str, np.ndarray] = {}
        for name in base_names:
            raw_emb = self._build_emb_features(name, dense_views[name], valid, fit=fit)
            if fit:
                self._scalers[name] = _fit_block_scaler(raw_emb)
            mean, std = self._scalers[name]
            matrices[name] = _apply_block_scaler(raw_emb, mean, std, weight=1.0)

        if self.feature_preset == "hybrid":
            if fit:
                self._raw_conv = RawMultiScaleConvExtractor(seed=self.seed)
                self._raw_conv.fit(x, observation_mask=observation_mask, device=self.encoder.device)
            assert self._raw_conv is not None
            raw_conv_feats = self._raw_conv.transform(x, observation_mask=observation_mask, device=self.encoder.device)
            if fit:
                self._scalers["raw_conv"] = _fit_block_scaler(raw_conv_feats)
            r_mean, r_std = self._scalers["raw_conv"]
            raw_scaled = _apply_block_scaler(raw_conv_feats, r_mean, r_std, weight=1.0)
            for name in base_names:
                # Balance embedding and raw feature norms by sqrt(dim) so neither branch dominates
                w_emb = 1.0 / np.sqrt(max(matrices[name].shape[1], 1))
                w_raw = 1.0 / np.sqrt(max(raw_scaled.shape[1], 1))
                matrices[f"hybrid_{name}"] = np.concatenate([matrices[name] * w_emb, raw_scaled * w_raw], axis=-1)
        return matrices

    def fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        observation_mask: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
    ) -> "TimestralClassifier":
        """Extract dense frozen embeddings and fit best linear or kernel LOO Ridge head."""
        del timestamps  # preserved in signature for backward compatibility
        self._qconvs = {}
        self._scalers = {}
        self._raw_conv = None
        matrices = self._extract_candidate_matrices(x, observation_mask=observation_mask, fit=True)

        head_types = ["linear", "kernel"] if self.head == "auto" else [self.head]
        self.loo_scores_ = {}
        best_mode: str | None = None
        best_head: LOORidgeClassifier | LOOKernelRidgeClassifier | None = None
        best_key: tuple[float, float] | None = None

        for feat_name, mat in matrices.items():
            for h_type in head_types:
                if h_type == "linear":
                    clf: LOORidgeClassifier | LOOKernelRidgeClassifier = LOORidgeClassifier(
                        alphas=self.alphas, scoring=self.scoring, device=self.encoder.device
                    )
                else:
                    clf = LOOKernelRidgeClassifier(
                        alphas=self.alphas, scoring=self.scoring, device=self.encoder.device
                    )
                clf.fit(mat, y)
                assert clf.loo_accuracy_ is not None and clf.loo_mse_ is not None and clf.best_alpha_ is not None
                tag = f"{feat_name}:{h_type}"
                self.loo_scores_[tag] = {
                    "loo_accuracy": clf.loo_accuracy_,
                    "loo_mse": clf.loo_mse_,
                    "best_alpha": clf.best_alpha_,
                }
                if isinstance(clf, LOOKernelRidgeClassifier) and clf.best_kernel_ is not None:
                    self.loo_scores_[tag]["kernel"] = clf.best_kernel_  # type: ignore[assignment]
                key = (-clf.loo_accuracy_, clf.loo_mse_) if self.scoring == "accuracy" else (clf.loo_mse_, -clf.loo_accuracy_)
                if best_key is None or key < best_key:
                    best_key = key
                    best_mode = tag
                    best_head = clf

        self.selected_mode_ = best_mode
        self.head_ = best_head
        return self

    def _transform_selected(
        self,
        x: ArrayLike,
        observation_mask: ArrayLike | None = None,
    ) -> np.ndarray:
        if self.selected_mode_ is None or self.head_ is None:
            raise RuntimeError("TimestralClassifier must be fitted before calling predict")
        feat_name = self.selected_mode_.split(":", 1)[0]
        matrices = self._extract_candidate_matrices(x, observation_mask=observation_mask, fit=False)
        return matrices[feat_name]

    def predict_proba(
        self,
        x: ArrayLike,
        observation_mask: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
    ) -> np.ndarray:
        """Predict class probabilities shaped `(N, C)`."""
        del timestamps
        feats = self._transform_selected(x, observation_mask=observation_mask)
        assert self.head_ is not None
        return self.head_.predict_proba(feats)

    def predict(
        self,
        x: ArrayLike,
        observation_mask: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
    ) -> np.ndarray:
        """Predict class labels shaped `(N,)`."""
        del timestamps
        feats = self._transform_selected(x, observation_mask=observation_mask)
        assert self.head_ is not None
        return self.head_.predict(feats)

    def score(
        self,
        x: ArrayLike,
        y: ArrayLike,
        observation_mask: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
    ) -> float:
        """Compute classification accuracy on `(x, y)`."""
        preds = self.predict(x, observation_mask=observation_mask, timestamps=timestamps)
        return float(np.mean(preds == np.asarray(y)))

    def classify(
        self,
        x_train: ArrayLike,
        y_train: ArrayLike,
        x_test: ArrayLike,
        train_mask: ArrayLike | None = None,
        test_mask: ArrayLike | None = None,
        train_timestamps: ArrayLike | None = None,
        test_timestamps: ArrayLike | None = None,
    ) -> ClassificationResult:
        """Fit on `(x_train, y_train)` and classify `x_test` in one call."""
        del train_timestamps, test_timestamps
        self.fit(x_train, y_train, observation_mask=train_mask)
        feats_test = self._transform_selected(x_test, observation_mask=test_mask)
        assert self.head_ is not None and self.head_.classes_ is not None and self.selected_mode_ is not None
        probs = self.head_.predict_proba(feats_test)
        preds = self.head_.classes_[np.argmax(probs, axis=1)]
        return ClassificationResult(
            predictions=preds,
            probabilities=probs,
            classes=self.head_.classes_.copy(),
            selected_mode=self.selected_mode_,
            loo_scores=dict(self.loo_scores_),
        )
