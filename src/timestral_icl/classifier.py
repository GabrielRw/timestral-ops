"""Closed form Leave One Out Ridge classification on frozen Timestral embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from timestral.forecaster import ArrayLike
from timestral_icl.encoder import TimestralEncoder


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.clip(exp_x.sum(axis=-1, keepdims=True), 1e-12, None)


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
    ) -> None:
        if scoring not in ("accuracy", "mse"):
            raise ValueError(f"scoring must be 'accuracy' or 'mse', got {scoring!r}")
        self.alphas = np.logspace(-3, 5, 25) if alphas is None else np.asarray(alphas, dtype=np.float64)
        self.scoring = scoring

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
        n_samples = z.shape[0]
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
            # Hat matrix diagonal includes 1/N contribution from the unpenalized intercept
            h = (1.0 / n_samples) + (u2 @ shrink)
            denom = np.clip(1.0 - h, 1e-6, None)[:, None]

            y_hat_centered = u @ (shrink[:, None] * ut_y)
            residuals = (y_centered - y_hat_centered) / denom
            loo_mse = float(np.mean(residuals * residuals))
            loo_preds = y_onehot - residuals
            loo_acc = float(np.mean(np.argmax(loo_preds, axis=1) == y_idx))

            if self.scoring == "accuracy":
                key = (-loo_acc, loo_mse)
            else:
                key = (loo_mse, -loo_acc)

            if best_key is None or key < best_key:
                best_key = key
                best_alpha = a
                best_acc = loo_acc
                best_mse = loo_mse
                best_residuals = residuals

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
        scores = self.decision_function(x)
        return self.classes_[np.argmax(scores, axis=1)]


class TimestralClassifier:
    """Few shot time series classifier built on frozen Timestral representations.

    Implements the TS-ICL v2 classification recipe (encoder embeddings, optional
    random 1D convolutions, and exact closed form LOO Ridge selection) on top of
    Apache 2.0 / Modified MIT licensed Timestral backbones.
    """

    def __init__(
        self,
        encoder: TimestralEncoder,
        representation_mode: Literal["auto", "last", "combined"] = "auto",
        bidirectional: bool = True,
        use_random_conv: bool = True,
        batch_size: int = 32,
        scoring: Literal["accuracy", "mse"] = "accuracy",
        alphas: Sequence[float] | np.ndarray | None = None,
        global_norm: bool = True,
    ) -> None:
        if representation_mode not in ("auto", "last", "combined"):
            raise ValueError(
                f"representation_mode must be 'auto', 'last', or 'combined', got {representation_mode!r}"
            )
        self.encoder = encoder
        self.representation_mode = representation_mode
        self.bidirectional = bidirectional
        self.use_random_conv = use_random_conv
        self.batch_size = batch_size
        self.scoring = scoring
        self.alphas = alphas
        self.global_norm = global_norm

        self.head_: LOORidgeClassifier | None = None
        self.selected_mode_: str | None = None
        self.loo_scores_: dict[str, dict[str, float]] = {}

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

    def fit(
        self,
        x: ArrayLike,
        y: ArrayLike,
        observation_mask: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
    ) -> "TimestralClassifier":
        """Extract frozen embeddings and fit an exact LOO Ridge classifier."""
        views = self.encoder.extract_feature_views(
            context=x,
            observation_mask=observation_mask,
            bidirectional=self.bidirectional,
            use_random_conv=self.use_random_conv,
            batch_size=self.batch_size,
            timestamps=timestamps,
            global_norm=self.global_norm,
        )

        candidates = ["last", "combined"] if self.representation_mode == "auto" else [self.representation_mode]
        self.loo_scores_ = {}
        best_mode: str | None = None
        best_head: LOORidgeClassifier | None = None
        best_key: tuple[float, float] | None = None

        for mode in candidates:
            head = LOORidgeClassifier(alphas=self.alphas, scoring=self.scoring)
            head.fit(views[mode], y)
            assert head.loo_accuracy_ is not None and head.loo_mse_ is not None and head.best_alpha_ is not None
            self.loo_scores_[mode] = {
                "loo_accuracy": head.loo_accuracy_,
                "loo_mse": head.loo_mse_,
                "best_alpha": head.best_alpha_,
            }
            key = (-head.loo_accuracy_, head.loo_mse_) if self.scoring == "accuracy" else (head.loo_mse_, -head.loo_accuracy_)
            if best_key is None or key < best_key:
                best_key = key
                best_mode = mode
                best_head = head

        self.selected_mode_ = best_mode
        self.head_ = best_head
        return self

    def _transform_selected(
        self,
        x: ArrayLike,
        observation_mask: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
    ) -> np.ndarray:
        if self.selected_mode_ is None or self.head_ is None:
            raise RuntimeError("TimestralClassifier must be fitted before calling predict")
        return self.encoder.extract_features(
            context=x,
            observation_mask=observation_mask,
            bidirectional=self.bidirectional,
            layer_mode=self.selected_mode_,
            use_random_conv=self.use_random_conv,
            batch_size=self.batch_size,
            timestamps=timestamps,
            global_norm=self.global_norm,
        )

    def predict_proba(
        self,
        x: ArrayLike,
        observation_mask: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
    ) -> np.ndarray:
        """Predict class probabilities shaped `(N, C)`."""
        feats = self._transform_selected(x, observation_mask=observation_mask, timestamps=timestamps)
        assert self.head_ is not None
        return self.head_.predict_proba(feats)

    def predict(
        self,
        x: ArrayLike,
        observation_mask: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
    ) -> np.ndarray:
        """Predict class labels shaped `(N,)`."""
        feats = self._transform_selected(x, observation_mask=observation_mask, timestamps=timestamps)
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
        self.fit(x_train, y_train, observation_mask=train_mask, timestamps=train_timestamps)
        feats_test = self._transform_selected(x_test, observation_mask=test_mask, timestamps=test_timestamps)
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
