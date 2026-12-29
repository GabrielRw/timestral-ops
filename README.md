<p align="center">
  <img src="assets/timestral_icon.svg" alt="Mistral Timestral icon" width="68" height="68">
</p>

<h1 align="center">timestral-ops</h1>

<p align="center">
  Few shot classification, zero shot bidirectional probabilistic imputation, and masked patch LoRA extensions for <strong>Mistral Timestral</strong>.
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/GabrielRw/timestral-ops/blob/main/notebooks/colab_benchmarks.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="Apache 2.0 License">
  <img src="https://img.shields.io/badge/Weights-Modified_MIT-orange.svg" alt="Modified MIT Weights">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg" alt="PyTorch">
</p>

<p align="center">
  <img src="assets/timestral_vs_timestral_ops.svg" alt="Comparison between vanilla Timestral and timestral-ops" width="900">
</p>

`mistralai/timestral` ships fast, compact, commercially friendly time series foundation models built strictly for forward forecasting. `EDF-Lab/ts-icl` shows how powerful unified imputation and frozen representation classification are, but releases its weights under a non commercial license. `timestral-ops` brings those practical workflows directly to unmodified `Timestral-5M`, `Timestral-28M`, `Timestral-123M`, and `Timestral-209M` checkpoints under Apache 2.0.

## At a Glance

| Capability | `mistralai/timestral` (Vanilla) | `timestral-ops` (This Repo) | `EDF-Lab/ts-icl` (`TS-ICL-v2`) |
| :--- | :--- | :--- | :--- |
| Probabilistic Forecasting | Yes (21 quantiles, covariates) | Yes (passthrough) | Yes |
| Bidirectional Gap Imputation | No (forward only) | **Yes** (zero shot dual pass fusion) | Yes (native continuous) |
| Few Shot Classification | No | **Yes** (frozen encoder + LOO Ridge) | Yes (frozen encoder + LOO Ridge) |
| Native Multivariate Attention | Yes | Yes (preserved in encoder & imputer) | Univariate focused |
| Continuous RoPE Timestamps | Discrete indices only | Yes (optional fractional timestamps) | Yes (Perceiver neural field) |
| UCR 18 A100 Runtime | N/A | **22.4 s** (`5M`) / **38.1 s** (`28M`) | 1,149.9 s (`39M`) |
| Commercial Use License | Yes (Apache 2.0 / Modified MIT) | **Yes** (Apache 2.0 / Modified MIT) | No (non commercial) |

## Verified A100 GPU Benchmarks (`NVIDIA A100-SXM4-40GB`)

<p align="center">
  <img src="assets/benchmarks_a100.svg" alt="Verified A100 GPU benchmarks for ETT imputation and UCR classification" width="900">
</p>

Executed end to end on identical public splits via [notebooks/colab_benchmarks.ipynb](notebooks/colab_benchmarks.ipynb), comparing Apache 2.0 `Timestral` extensions against `MiniROCKET` and non commercial `TS-ICL-v2` (`taharnbl/TS-ICL`, `tsicl-v2.ckpt`).

### 1. Full `ETT` Imputation Mean (`ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`)

Strict chronological split (75% train, 25% held out test; `404` training windows and `68` held out test windows across all four datasets).

| Method | Block Len | MAE | RMSE | Pinball | 80% Cov |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Linear Interpolation | 16 | 1.5728 | 2.1992 | N/A | N/A |
| Timestral-5M Forward | 16 | 1.6086 | 2.2838 | 0.5578 | 71.0% |
| **Timestral-5M Bidirectional (zero shot)** | **16** | **0.8973** | **1.3699** | **0.3177** | **78.3%** |
| Timestral-5M Bidir LoRA (404 wins, 8 ep) | 16 | 2.0380 | 2.7683 | 0.7382 | 76.6% |
| TS-ICL-v2 (39M, non commercial) | 16 | 0.7345 | 1.2331 | 0.2373 | 80.2% |
| Linear Interpolation | 32 | 1.7485 | 2.4084 | N/A | N/A |
| Timestral-5M Forward | 32 | 1.7132 | 2.4562 | 0.6193 | 78.0% |
| **Timestral-5M Bidirectional (zero shot)** | **32** | **1.1994** | **1.7148** | **0.4206** | **80.9%** |
| Timestral-5M Bidir LoRA (404 wins, 8 ep) | 32 | 2.3576 | 3.0936 | 0.8280 | 72.3% |
| TS-ICL-v2 (39M, non commercial) | 32 | 1.0168 | 1.4965 | 0.3304 | 77.5% |
| Linear Interpolation | 64 | 2.2175 | 2.9805 | N/A | N/A |
| Timestral-5M Forward | 64 | 2.4123 | 3.2345 | 0.8439 | 81.7% |
| **Timestral-5M Bidirectional (zero shot)** | **64** | **1.6827** | **2.2939** | **0.5947** | **81.6%** |
| Timestral-5M Bidir LoRA (404 wins, 8 ep) | 64 | 3.0222 | 3.8446 | 1.0622 | 66.9% |
| TS-ICL-v2 (39M, non commercial) | 64 | 1.6355 | 2.2992 | 0.5490 | 78.6% |

Key findings:
* Zero shot bidirectional fusion (`TimestralImputer`) on `Timestral-5M` cuts MAE by **44%** at 16 steps (`1.6086` to `0.8973`), **30%** at 32 steps (`1.7132` to `1.1994`), and **30%** at 64 steps (`2.4123` to `1.6827`) versus forward only `Timestral-5M`.
* On 64 step gaps across all 4 `ETT` datasets, zero shot Apache 2.0 `Timestral-5M` (5M parameters) edges out non commercial `TS-ICL-v2` (39M) on RMSE (`2.2939` vs `2.2992`) with calibrated `81.6%` coverage.
* **Honest negative finding on `BidirectionalTimestralLoRA`**: Switching a causally pretrained `Timestral-5M` backbone into single pass bidirectional attention disrupts its pretrained attention prior; 8 epochs of rank 8 LoRA on 404 windows (`epoch pinball loss: 1.0402 -> 0.8846`) did not recover zero shot dual pass fusion accuracy.

### 2. `UCR` Univariate Classification (18 of 20 Datasets)

| Model | Mean Acc | Mean Rank | Total Sec |
| :--- | :--- | :--- | :--- |
| TS-ICL-v2 (39M, non commercial) | 0.9551 | 1.7222 | 1149.89 |
| MiniROCKET | 0.9515 | 1.9444 | 53.47 |
| Timestral-5M (zero shot frozen) | 0.9096 | 3.1944 | **22.37** |
| Timestral-28M (zero shot frozen) | 0.9070 | 3.1389 | 38.07 |

Frozen `Timestral-5M` runs **51x faster** than `TS-ICL-v2`, beats both `TS-ICL-v2` and `MiniROCKET` on `Beef` (`0.9333` vs `0.8000` / `0.8333`) and `ItalyPowerDemand` (`0.9699` vs `0.9602` / `0.9640`), and ties at `1.0000` on `Coffee` and `Trace`. It trails mainly on short, sharp spike series (`TwoLeadECG`, `FaceFour`, `Lightning7`), where `patch_size = 32` compresses the waveform into only a few coarse tokens.

<details>
<summary>Expand per dataset UCR results (18 datasets; 2 Zenodo HTTP 504 skips)</summary>

Two datasets (`SyntheticControl` and `MoteStrain`) hit transient Zenodo HTTP 504 errors during download.

| Dataset | MiniROCKET | TS-ICL-v2 | Timestral-28M | Timestral-5M |
| :--- | :--- | :--- | :--- | :--- |
| ArrowHead | 0.8514 | 0.8914 | 0.7886 | 0.8114 |
| Beef | 0.8333 | 0.8000 | 0.9333 | 0.9333 |
| CBF | 0.9989 | 1.0000 | 0.9044 | 0.8933 |
| Coffee | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| ECG200 | 0.9100 | 0.9100 | 0.8300 | 0.9000 |
| ECG5000 | 0.9440 | 0.9460 | 0.9433 | 0.9389 |
| FaceFour | 0.9886 | 0.9773 | 0.7955 | 0.8409 |
| FordA | 0.9508 | 0.9576 | 0.9356 | 0.9394 |
| GunPoint | 0.9933 | 1.0000 | 0.9733 | 0.9733 |
| ItalyPowerDemand | 0.9640 | 0.9602 | 0.9670 | 0.9699 |
| Lightning7 | 0.8082 | 0.8630 | 0.6575 | 0.6438 |
| OliveOil | 0.9333 | 0.9333 | 0.9000 | 0.9000 |
| Plane | 1.0000 | 1.0000 | 0.9905 | 0.9905 |
| Strawberry | 0.9838 | 0.9730 | 0.9703 | 0.9703 |
| SwedishLeaf | 0.9696 | 0.9824 | 0.9200 | 0.9136 |
| Trace | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| TwoLeadECG | 0.9982 | 0.9982 | 0.8183 | 0.7568 |
| Wafer | 0.9994 | 1.0000 | 0.9977 | 0.9976 |

</details>

### 3. `UEA` Multivariate Classification (All 8 Datasets)

| Model | Mean Acc | Mean Rank | Total Sec |
| :--- | :--- | :--- | :--- |
| MiniROCKET | 0.9551 | 1.2500 | 18.42 |
| Timestral-28M (zero shot frozen) | 0.9138 | 2.3750 | 14.51 |
| Timestral-5M (zero shot frozen) | 0.9023 | 2.3750 | **12.57** |

Both `Timestral-5M` and `Timestral-28M` run faster than `MiniROCKET` and beat it on `UWaveGestureLibrary` (`0.9500` and `0.9344` vs `0.9312`).

<details>
<summary>Expand per dataset UEA multivariate results (8 datasets)</summary>

| Dataset | MiniROCKET | Timestral-28M | Timestral-5M |
| :--- | :--- | :--- | :--- |
| ArticularyWordRecognition | 0.9933 | 0.9900 | 0.9867 |
| BasicMotions | 1.0000 | 0.9750 | 0.8250 |
| ERing | 0.9815 | 0.9259 | 0.9704 |
| Epilepsy | 1.0000 | 0.9855 | 0.9348 |
| Libras | 0.9111 | 0.8556 | 0.8778 |
| NATOPS | 0.9222 | 0.7556 | 0.8056 |
| RacketSports | 0.9013 | 0.8882 | 0.8684 |
| UWaveGestureLibrary | 0.9312 | 0.9344 | 0.9500 |

</details>

## Real World Industrial Validation (Apple M4 CPU, Zero Training)

Built alongside [Cheesestral](https://github.com/GabrielRw/Cheesestral), an offline cold storage and cheese cave monitoring engine powered by `Timestral`.

### Multivariate Door Opening Classification (Strict Chronological Split at `2024-09-06`)

6 real channels (`SENSOR01`, `SENSOR02`, and `SENSOR04` temperature and humidity from the University of Hohenheim cold storage room at 1 minute resolution, 32 minute windows; `train = 30 pos / 30 neg`, `test = 22 pos / 22 neg`, zero temporal leakage across days).

| Model | Mode | LOO Acc | Test Acc | Bal Acc | Sec |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Raw Summary Stats + LOO Ridge | stats | 0.9833 | 0.7273 | 0.7273 | 0.01 |
| **Timestral-5M** | combined | 1.0000 | **0.8636** | **0.8636** | **0.10** |
| **Timestral-28M** | combined | 1.0000 | **0.8636** | **0.8636** | 0.18 |

<details>
<summary>Expand real world cold storage &amp; HVAC imputation table (3 sites, 32 step gaps)</summary>

| Site | Model | Method | MAE | RMSE | Pinball | 80% Cov | Width | Sec |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| cheese-factory-wip | Baseline | Linear Interpolation | 0.6709 | 0.9672 | N/A | N/A | N/A | 0.00 |
| cheese-factory-wip | Timestral-5M | Forward Only | 0.7066 | 1.2648 | 0.2326 | 77.1% | 2.0115 | 0.03 |
| cheese-factory-wip | Timestral-5M | Bidirectional | 0.4540 | 0.7847 | 0.1679 | 77.1% | 1.7661 | 0.06 |
| cheese-factory-wip | Timestral-28M | Forward Only | 0.6862 | 1.2510 | 0.2195 | 84.4% | 2.0658 | 0.08 |
| cheese-factory-wip | Timestral-28M | Bidirectional | 0.4311 | 0.7733 | 0.1597 | 80.2% | 1.7131 | 0.16 |
| hohenheim-cold-room | Baseline | Linear Interpolation | 0.7222 | 1.1303 | N/A | N/A | N/A | 0.00 |
| hohenheim-cold-room | Timestral-5M | Forward Only | 0.7753 | 1.2657 | 0.2926 | 78.1% | 2.8295 | 0.02 |
| hohenheim-cold-room | Timestral-5M | Bidirectional | 0.7717 | 1.2622 | 0.2817 | 75.0% | 1.8661 | 0.05 |
| hohenheim-cold-room | Timestral-28M | Forward Only | 0.7679 | 1.2530 | 0.2870 | 78.1% | 2.8263 | 0.07 |
| hohenheim-cold-room | Timestral-28M | Bidirectional | 0.7064 | 1.1820 | 0.2639 | 72.9% | 1.7932 | 0.13 |
| hospital-ahu03 | Baseline | Linear Interpolation | 2.7159 | 3.3701 | N/A | N/A | N/A | 0.00 |
| hospital-ahu03 | Timestral-5M | Forward Only | 2.4591 | 3.1737 | 0.8529 | 65.1% | 6.3138 | 0.02 |
| hospital-ahu03 | Timestral-5M | Bidirectional | 1.2858 | 1.7139 | 0.4284 | 87.5% | 4.7158 | 0.05 |
| hospital-ahu03 | Timestral-28M | Forward Only | 2.4476 | 3.0942 | 0.8292 | 67.2% | 6.6524 | 0.07 |
| hospital-ahu03 | Timestral-28M | Bidirectional | 1.2567 | 1.6620 | 0.4266 | 86.5% | 4.8237 | 0.13 |

On `hohenheim-cold-room`, `Timestral-5M` slightly trails linear interpolation (`0.7717` vs `0.7222`), while `Timestral-28M` bidirectional fusion edges past it (`0.7064`) with narrower intervals (`1.7932` vs `2.8263`).

</details>

<details>
<summary>Expand synthetic multi seasonal imputation baseline (Timestral-5M, CPU)</summary>

8 multi seasonal synthetic series (`length=320`, `seed=123`):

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

</details>

## Installation

```bash
pip install "git+https://github.com/GabrielRw/timestral-ops.git"
# Or editable from source with benchmark and test extras:
pip install -e ".[benchmarks,dev]"
```

Requires Python 3.10+ and `mistralai/timestral` (installed automatically).

## Quickstart

### Zero Shot Bidirectional Imputation

```python
import numpy as np
from timestral_ops import TimestralImputer

imputer = TimestralImputer.from_pretrained("mistralai/Timestral-5M", device="cpu")
series = np.sin(np.linspace(0, 16 * np.pi, 320)).astype(np.float32)
series[120:152] = np.nan

imp = imputer.impute(series, direction="bidirectional")
filled = imp.filled_median   # observed entries remain bit identical
quantiles = imp.quantiles    # shape (320, 21), monotone across quantiles
```

### Few Shot Classification (Exact SVD LOO Ridge)

```python
from timestral_ops import TimestralClassifier

clf = TimestralClassifier.from_pretrained(
    "mistralai/Timestral-5M",
    device="cpu",
    representation_mode="auto",  # selects best of "last" vs "combined" via exact LOO error
)
result = clf.classify(X_train, y_train, X_test)
print(result.selected_mode, result.loo_scores)
```

### Frozen Encoder Embeddings

```python
import numpy as np
from timestral_ops import TimestralEncoder

encoder = TimestralEncoder.from_pretrained("mistralai/Timestral-5M", device="cpu")
x = np.random.randn(4, 2, 256).astype(np.float32)
x[0, 1, 64:96] = np.nan

out = encoder.encode(x, bidirectional=True, layers="all", global_norm=True)
print(out.patch_embeddings.shape)  # (4, 2, 8, d_model)
```

## Reproduce Benchmarks & Visuals

```bash
# UCR and UEA suites (GPU recommended):
python benchmarks/ucr_classification.py --suite both --models mistralai/Timestral-5M mistralai/Timestral-28M --device cuda

# Real CSV telemetry imputation (supports comma or semicolon delimiters):
python benchmarks/imputation_benchmark.py --model mistralai/Timestral-28M --csv path/to/data.csv --column Temperature --downsample 180

# Regenerate README SVG visuals from live Timestral-5M inference and verified metrics:
python scripts/generate_assets.py
```

## Honest Limitations

* **Fixed patch grid vs continuous neural field encoders**: `Timestral` operates on discrete patches (`patch_size = 32`). Passing continuous float timestamps into `SinCosRoPE` adjusts relative patch positions smoothly, but cannot resolve sub patch asynchronous timestamps natively the way a Perceiver style continuous model like `EDF-Lab/ts-icl` can without full pretraining.
* **Small data LoRA vs dual pass fusion**: Single pass `BidirectionalTimestralLoRA` trained on 404 ETT windows underperformed zero shot dual pass fusion. Keep bidirectional inference on `TimestralImputer` unless fine tuning on a much larger multi domain corpus.
* **Remaining GPU evaluations**: `Timestral-123M` and `Timestral-209M` have not yet been evaluated on UCR, UEA, and ETT, and two UCR datasets (`SyntheticControl` and `MoteStrain`) can be retried once Zenodo stabilizes.

## License and Attribution

Licensed under Apache License 2.0. See [LICENSE](LICENSE) for full terms. Builds exclusively on `mistralai/timestral` (Apache 2.0 code, Modified MIT weights) and does not bundle code or weights from `EDF-Lab/ts-icl`. The `Timestral` icon (`assets/timestral_icon.svg`) is sourced from official Mistral AI brand assets (`https://mistral.ai/fr/brand/`).
