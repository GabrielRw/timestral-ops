"""Classification, probabilistic imputation, and bidirectional LoRA for Timestral."""

try:
    import timestral as _timestral  # noqa: F401
except ModuleNotFoundError as exc:
    if exc.name == "timestral":
        raise ImportError(
            "timestral-ops requires Mistral Timestral, which is not yet published on PyPI. "
            'Install it first with: pip install "git+https://github.com/mistralai/timestral.git"'
        ) from exc
    raise

from timestral_ops.classifier import (
    ClassificationResult,
    LOOKernelRidgeClassifier,
    LOORidgeClassifier,
    TimestralClassifier,
)
from timestral_ops.encoder import (
    EncoderOutput,
    QuantileConvFeatureExtractor,
    RandomConvFeatureExtractor,
    RawMultiScaleConvExtractor,
    TimestralEncoder,
)
from timestral_ops.imputer import ImputationResult, MissingBlock, TimestralImputer
from timestral_ops.lora import (
    BidirectionalTimestralLoRA,
    LoRAConfig,
    LoRALinear,
    count_parameters,
    generate_synthetic_series,
    inject_lora_adapters,
    pinball_quantile_loss,
    train_bidirectional_imputer,
)

__version__ = "0.2.1"

__all__ = [
    "BidirectionalTimestralLoRA",
    "ClassificationResult",
    "EncoderOutput",
    "ImputationResult",
    "LOOKernelRidgeClassifier",
    "LOORidgeClassifier",
    "LoRAConfig",
    "LoRALinear",
    "MissingBlock",
    "QuantileConvFeatureExtractor",
    "RandomConvFeatureExtractor",
    "RawMultiScaleConvExtractor",
    "TimestralClassifier",
    "TimestralEncoder",
    "TimestralImputer",
    "__version__",
    "count_parameters",
    "generate_synthetic_series",
    "inject_lora_adapters",
    "pinball_quantile_loss",
    "train_bidirectional_imputer",
]
