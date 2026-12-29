# timestral-icl

Standalone Apache 2.0 extensions that bring `TS-ICL` style classification, probabilistic missing block imputation, and bidirectional LoRA fine tuning to Mistral AI's `Timestral` family (`Timestral-5M`, `Timestral-28M`, `Timestral-123M`, and `Timestral-209M`).

## Why This Exists

`mistralai/timestral` ships a fast, compact, commercially friendly (Apache 2.0 code, Modified MIT weights) foundation model dedicated strictly to multivariate probabilistic forecasting. `EDF-Lab/ts-icl` demonstrates how strong frozen time series representations and continuous imputation can be, but releases its weights under a non commercial license.

`timestral-icl` implements those practical capabilities on top of unmodified `Timestral` checkpoints:

1. **Frozen Representation Extraction (`TimestralEncoder`)**: Extracts single or multi layer contextual patch embeddings under causal or bidirectional attention masks, keeps native `NaN` missingness masks intact, handles multivariate cross channel attention, and passes optional continuous float timestamps directly into `Timestral`'s `SinCosRoPE` layer.
2. **Exact Closed Form Few Shot Classification (`TimestralClassifier`)**: Pairs frozen `Timestral` patch embeddings and deterministic 1D random convolutions (`RandomConvFeatureExtractor`) with an exact SVD Leave One Out Ridge head (`LOORidgeClassifier`). Matches the `TS-ICL v2` recipe without requiring neural retraining or a separate validation split.
3. **Zero Shot Probabilistic Block Imputation (`TimestralImputer`)**: Runs native `Timestral` forecasts forward from the left side of each missing block and backward from the reversed right side, preserving genuine `NaN` gaps in context, and blends both quantile fans via cosine boundary weights and inverse interval sharpness.
4. **Bidirectional Masked Patch LoRA (`BidirectionalTimestralLoRA`)**: Pure PyTorch LoRA adapters targeting `wQKV`, `wO`, `w12`, and `w3` inside `Timestral`'s Transformer layers. Activates `Timestral`'s existing bidirectional attention across both left and right observed context simultaneously so masked interior blocks reconstruct in a single forward pass.

## Installation

```bash
pip install -e .
# Optional UCR Archive and plotting benchmark extras:
pip install -e ".[benchmarks,dev]"
```

Requires Python 3.10+ and `mistralai/timestral` (installed automatically from GitHub).

## Quickstart

### 1. Frozen Encoder Embeddings

```python
import numpy as np
from timestral_icl import TimestralEncoder

encoder = TimestralEncoder.from_pretrained("mistralai/Timestral-5M", device="cpu")
x = np.random.randn(4, 2, 256).astype(np.float32)
x[0, 1, 64:96] = np.nan

out = encoder.encode(x, bidirectional=True, layers="all", global_norm=True)
print(out.patch_embeddings.shape)  # (4, 2, 8, d_model)
```

### 2. Few Shot Classification with Exact LOO Ridge

```python
from timestral_icl import TimestralClassifier

clf = TimestralClassifier.from_pretrained(
    "mistralai/Timestral-5M",
    device="cpu",
    representation_mode="auto",  # selects best of "last" vs "combined" via exact LOO error
)
result = clf.classify(X_train, y_train, X_test)
print(result.selected_mode, result.loo_scores)
```

### 3. Zero Shot Bidirectional Probabilistic Imputation

```python
import numpy as np
from timestral_icl import TimestralImputer

imputer = TimestralImputer.from_pretrained("mistralai/Timestral-5M", device="cpu")
series = np.sin(np.linspace(0, 16 * np.pi, 320)).astype(np.float32)
series[120:152] = np.nan

imp = imputer.impute(series, direction="bidirectional")
filled = imp.filled_median       # observed entries remain bit identical
quantiles = imp.quantiles        # shape (320, 21), monotone across quantiles
```

### 4. Bidirectional LoRA Fine Tuning

```python
from timestral_icl import (
    BidirectionalTimestralLoRA,
    LoRAConfig,
    count_parameters,
    generate_synthetic_series,
    train_bidirectional_imputer,
)

model = BidirectionalTimestralLoRA.from_pretrained(
    "mistralai/Timestral-5M",
    device="cuda",
    lora_config=LoRAConfig(rank=8, alpha=16.0, dropout=0.05),
)
print(count_parameters(model))

train_data = generate_synthetic_series(n_series=2048, length=320, seed=42)
losses = train_bidirectional_imputer(model, train_data, epochs=10, batch_size=32, lr=2e-4)
model.save_lora_weights("checkpoints/timestral_5m_bidir_lora.pt")
```

## Verified Local Benchmarks (Apple M4 CPU, Zero Training)

### 1. Real World Masked Block Imputation (`block_len=32`, `n_windows=6`, `length=320`)

Reproduce locally against three real sensor datasets (artisan cheese factory WIP cold room at 15 min resolution, University of Hohenheim cold storage room at 15 min resolution, and Hospital AHU03 air handling unit):

```bash
python benchmarks/real_telemetry_benchmark.py --data-root /path/to/data/raw --local-files-only
```

| Site | Model | Method | Block Len | MAE | RMSE | Pinball | 80% Cov | Width | Sec |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| cheese-factory-wip | Baseline | Linear Interpolation | 32 | 0.6709 | 0.9672 | N/A | N/A | N/A | 0.00 |
| cheese-factory-wip | Timestral-5M | Timestral Forward Only | 32 | 0.7066 | 1.2648 | 0.2326 | 77.1% | 2.0115 | 0.03 |
| cheese-factory-wip | Timestral-5M | Timestral Bidirectional | 32 | 0.4540 | 0.7847 | 0.1679 | 77.1% | 1.7661 | 0.06 |
| cheese-factory-wip | Timestral-28M | Timestral Forward Only | 32 | 0.6862 | 1.2510 | 0.2195 | 84.4% | 2.0658 | 0.08 |
| cheese-factory-wip | Timestral-28M | Timestral Bidirectional | 32 | 0.4311 | 0.7733 | 0.1597 | 80.2% | 1.7131 | 0.16 |
| hohenheim-cold-room | Baseline | Linear Interpolation | 32 | 0.7222 | 1.1303 | N/A | N/A | N/A | 0.00 |
| hohenheim-cold-room | Timestral-5M | Timestral Forward Only | 32 | 0.7753 | 1.2657 | 0.2926 | 78.1% | 2.8295 | 0.02 |
| hohenheim-cold-room | Timestral-5M | Timestral Bidirectional | 32 | 0.7717 | 1.2622 | 0.2817 | 75.0% | 1.8661 | 0.05 |
| hohenheim-cold-room | Timestral-28M | Timestral Forward Only | 32 | 0.7679 | 1.2530 | 0.2870 | 78.1% | 2.8263 | 0.07 |
| hohenheim-cold-room | Timestral-28M | Timestral Bidirectional | 32 | 0.7064 | 1.1820 | 0.2639 | 72.9% | 1.7932 | 0.13 |
| hospital-ahu03 | Baseline | Linear Interpolation | 32 | 2.7159 | 3.3701 | N/A | N/A | N/A | 0.00 |
| hospital-ahu03 | Timestral-5M | Timestral Forward Only | 32 | 2.4591 | 3.1737 | 0.8529 | 65.1% | 6.3138 | 0.02 |
| hospital-ahu03 | Timestral-5M | Timestral Bidirectional | 32 | 1.2858 | 1.7139 | 0.4284 | 87.5% | 4.7158 | 0.05 |
| hospital-ahu03 | Timestral-28M | Timestral Forward Only | 32 | 2.4476 | 3.0942 | 0.8292 | 67.2% | 6.6524 | 0.07 |
| hospital-ahu03 | Timestral-28M | Timestral Bidirectional | 32 | 1.2567 | 1.6620 | 0.4266 | 86.5% | 4.8237 | 0.13 |

Takeaways (reported honestly):
* On `cheese-factory-wip` (8 hour gap), forward only `Timestral-5M` and `Timestral-28M` slightly trail linear interpolation, whereas zero shot bidirectional fusion cuts MAE to `0.4311` (`Timestral-28M`, 36% better than linear and 37% better than forward only) with `80.2%` coverage on the 80% interval.
* On `hospital-ahu03`, bidirectional fusion cuts MAE by more than half versus linear interpolation (`2.7159` to `1.2567`) and nearly halves forward only MAE (`2.4476` to `1.2567`).
* On `hohenheim-cold-room`, `Timestral-5M` slightly trails linear interpolation (`0.7717` vs `0.7222`), while `Timestral-28M` bidirectional fusion edges out linear interpolation (`0.7064` vs `0.7222`) and narrows interval width from `2.8263` down to `1.7932`.

### 2. Real World Multivariate Door Opening Classification (Strict Chronological Split)

Evaluated on real University of Hohenheim cold storage logs (`SENSOR01`, `SENSOR02`, and `SENSOR04` temperature and humidity, 6 multivariate channels at 1 minute resolution, 32 minute windows) with a strict chronological day split at `2024-09-06` (`train = 30 pos / 30 neg`, `test = 22 pos / 22 neg`, zero temporal leakage across days).

| Model | Mode | LOO Acc | Test Acc | Bal Acc | Sec |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Raw Summary Stats + LOO Ridge | stats | 0.9833 | 0.7273 | 0.7273 | 0.01 |
| Timestral-5M | combined | 1.0000 | 0.8636 | 0.8636 | 0.10 |
| Timestral-28M | combined | 1.0000 | 0.8636 | 0.8636 | 0.18 |

Both frozen `Timestral-5M` and `Timestral-28M` outperform the standardized summary statistics Ridge baseline by `+13.6` percentage points on unseen future days in under `0.20` seconds on CPU.

### 3. Synthetic Multi Seasonal Imputation Baseline (`Timestral-5M`, Apple M4 CPU)

Reproduce locally with:

```bash
python benchmarks/imputation_benchmark.py --model mistralai/Timestral-5M --local-files-only
```

Default benchmark uses 8 multi seasonal synthetic series (`length=320`, `seed=123`) with centered contiguous missing blocks of length 16, 32, and 64 steps:

| Method | Block Len | MAE | RMSE | Pinball | 80% Cov | Width | Seconds |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Linear Interpolation | 16 | 0.6520 | 0.8658 | N/A | N/A | N/A | 0.00 |
| Timestral Forward Only | 16 | 0.4058 | 0.5051 | 0.1247 | 89.1% | 1.3904 | 0.04 |
| Timestral Bidirectional | 16 | 0.2074 | 0.2567 | 0.0716 | 88.3% | 0.8659 | 0.08 |
| Linear Interpolation | 32 | 1.2027 | 1.5907 | N/A | N/A | N/A | 0.00 |
| Timestral Forward Only | 32 | 0.4722 | 0.5760 | 0.1540 | 84.4% | 1.5191 | 0.03 |
| Timestral Bidirectional | 32 | 0.2960 | 0.3911 | 0.1023 | 89.1% | 1.2861 | 0.07 |
| Linear Interpolation | 64 | 1.3568 | 1.6603 | N/A | N/A | N/A | 0.00 |
| Timestral Forward Only | 64 | 0.7420 | 0.9569 | 0.2579 | 84.4% | 2.9870 | 0.04 |
| Timestral Bidirectional | 64 | 0.4955 | 0.6249 | 0.1672 | 88.7% | 1.9841 | 0.07 |

You can also evaluate on any real CSV telemetry column (comma or semicolon delimited, with optional block downsampling):

```bash
python benchmarks/imputation_benchmark.py --model mistralai/Timestral-28M --csv path/to/data.csv --column Temperature --downsample 180
```

## Standard Public Benchmarks and Google Colab GPU Notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GabrielRw/timestral-icl/blob/main/notebooks/colab_benchmarks.ipynb)

Repository URL: `https://github.com/GabrielRw/timestral-icl`

Open [notebooks/colab_benchmarks.ipynb](notebooks/colab_benchmarks.ipynb) in Google Colab with an L4, A100, or H100 runtime (included with Google AI Ultra). The notebook evaluates three standard public ML suites on identical splits:

1. **Suite 1 (`UCR`, 20 classic univariate datasets)**: `GunPoint`, `Coffee`, `ECG200`, `ECG5000`, `FordA`, `Wafer`, `ItalyPowerDemand`, `TwoLeadECG`, `SyntheticControl`, `Trace`, `ArrowHead`, `Plane`, `Beef`, `MoteStrain`, `SwedishLeaf`, `Strawberry`, `CBF`, `FaceFour`, `Lightning7`, and `OliveOil`, comparing `Timestral-5M`, `Timestral-28M` (optional `Timestral-123M`), `MiniROCKET`, and optional `TS-ICL v2` with mean accuracy, mean rank, CSV export, and chart.
2. **Suite 2 (`UEA`, 8 classic multivariate datasets)**: `BasicMotions`, `Epilepsy`, `NATOPS`, `RacketSports`, `ArticularyWordRecognition`, `ERing`, `Libras`, and `UWaveGestureLibrary`, evaluating native cross variate attention against `MiniROCKET`.
3. **Suite 3 (`ETT`, all 4 datasets: `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`)**: strict chronological 75% train and 25% held out test split on the `OT` target, GPU training of `BidirectionalTimestralLoRA` (`Timestral-5M`) on the training splits only, and evaluation against Linear Interpolation, Forward Only `Timestral-5M`, Zero Shot Bidirectional `TimestralImputer`, and optional `TS-ICL v2` across block lengths 16, 32, and 64.

Standalone CLI for UCR and UEA benchmarks:

```bash
python benchmarks/ucr_classification.py --suite both --models mistralai/Timestral-5M mistralai/Timestral-28M --device cuda --output-json results/archive.json
```

## Honest Limitations

* **Fixed patch grid vs continuous neural field encoders**: `Timestral` operates on discrete patches (`patch_size = 32`). Passing continuous float timestamps into `SinCosRoPE` adjusts relative patch positions smoothly, but cannot resolve arbitrary sub patch asynchronous timestamps natively the way a Perceiver style continuous model like `EDF-Lab/ts-icl` can without full pretraining.
* **Pending head to head GPU comparisons**: Local CPU benchmarks cover real cold storage and HVAC datasets (`Timestral-5M` and `Timestral-28M` only). Public UCR, UEA, and full ETT comparisons against `MiniROCKET` and `TS-ICL v2` plus GPU trained `BidirectionalTimestralLoRA` results should be generated with [notebooks/colab_benchmarks.ipynb](notebooks/colab_benchmarks.ipynb) and added honestly alongside every baseline win or loss.
* **License distinction**: This repository is licensed under Apache License 2.0 and builds exclusively on `mistralai/timestral` (Apache 2.0 code, Modified MIT weights). It does not bundle code or weights from `EDF-Lab/ts-icl`.

## License

Apache License 2.0. See [LICENSE](LICENSE) for full terms.
