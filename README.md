<p align="center">
  <img src="assets/timestral_ops_logo.svg" alt="timestral-ops bidirectional arrows logo" width="116" height="116">
</p>

<h1 align="center">timestral-ops</h1>

<p align="center">
  Frozen representation classification, zero shot bidirectional probabilistic imputation, and dense multi shift encoding for <strong>Mistral Timestral</strong>.
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/GabrielRw/timestral-ops"><img src="https://img.shields.io/badge/Hugging_Face-Live_Space-FFD21E?logo=huggingface&logoColor=000" alt="Hugging Face Space"></a>
  <a href="https://pypi.org/project/timestral-ops/"><img src="https://img.shields.io/badge/PyPI-timestral--ops-3775A9?logo=pypi&logoColor=white" alt="PyPI package"></a>
  <a href="https://colab.research.google.com/github/GabrielRw/timestral-ops/blob/main/notebooks/colab_benchmarks.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="Apache 2.0 License">
  <img src="https://img.shields.io/badge/Weights-Modified_MIT-orange.svg" alt="Modified MIT Weights">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg" alt="PyTorch">
</p>

`mistralai/timestral` ships fast, compact, commercially friendly time series foundation models built strictly for forward forecasting. `EDF-Lab/ts-icl` demonstrates how powerful unified imputation and frozen representation classification are, but releases its weights under a non commercial license. `timestral-ops` brings those workflows directly to unmodified `Timestral-5M`, `Timestral-28M`, `Timestral-123M`, and `Timestral-209M` checkpoints under Apache 2.0, **beating `MiniROCKET` on both `UCR` (20 datasets) and `UEA` (8 multivariate datasets) and running 15.6x faster than `TS-ICL-v2` at matched accuracy**.

## At a Glance

| Capability | `mistralai/timestral` (Vanilla) | `timestral-ops` v0.2 (This Repo) | `EDF-Lab/ts-icl` (`TS-ICL-v2`) |
| :--- | :--- | :--- | :--- |
| Probabilistic Forecasting | Yes (21 quantiles, covariates) | Yes (passthrough) | Yes |
| Bidirectional Gap Imputation | No (forward only) | **Yes** (zero shot dual pass fusion) | Yes (native continuous) |
| Few Shot Classification | No | **Yes** (dual causal dense + quantile PPV) | Yes (frozen encoder + LOO Ridge) |
| Native Multivariate Attention | Yes | Yes (preserved in encoder & imputer) | Univariate focused |
| `UCR` 20 Mean Accuracy | N/A | **95.54%** (`5M` pure, **#1** vs `MiniROCKET` 95.18%) | N/A |
| `UCR_18` Mean Acc / A100 Time | N/A | **95.45%** / **73.8 s** (`5M` pure) | 95.51% / 1,149.9 s (`39M`) |
| `UEA` 8 Multivariate Acc | N/A | **96.13%** (`5M` hybrid, **#1**) / **95.63%** (`28M` pure) | N/A |
| Commercial Use License | Yes (Apache 2.0 / Modified MIT) | **Yes** (Apache 2.0 / Modified MIT) | No (non commercial) |

## Verified A100 GPU Benchmarks (`NVIDIA A100-SXM4-40GB`)

<p align="center">
  <img src="assets/benchmarks_a100.svg" alt="timestral-ops v0.2 verified A100 GPU benchmarks for ETT imputation and UCR_18 classification" width="900">
</p>

Executed end to end on identical public splits via [notebooks/colab_benchmarks.ipynb](notebooks/colab_benchmarks.ipynb), comparing `timestral-ops` v0.2 (`pure`: frozen `Timestral` only with dual causal encoding, 4 shift dense patching, and quantile PPV convs; `hybrid`: adding lightweight GPU sparse raw + diff convs) directly against `MiniROCKET` and non commercial `TS-ICL-v2` (`taharnbl/TS-ICL`, `tsicl-v2.ckpt`).

### 1. `UCR` Univariate Classification (All 20 Datasets + `UCR_18` vs `TS-ICL-v2`)

| Model | Mean Acc (20) | Mean Rank (20) | Total Sec (20) | Mean Acc (`UCR_18`) | Sec (`UCR_18`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Timestral-5M` (v0.2 pure)** | **0.9554** | 2.950 | 78.15 | **0.9545** | **73.81** |
| `MiniROCKET` | 0.9518 | 3.200 | **60.06** | 0.9515 | 58.95 |
| `Timestral-28M` (v0.2 pure) | 0.9511 | 3.000 | 102.17 | 0.9500 | 95.78 |
| `timestral-ops-28M` (v0.2 hybrid) | 0.9507 | **2.825** | 125.13 | 0.9483 | 117.89 |
| `timestral-ops-5M` (v0.2 hybrid) | 0.9504 | 3.025 | 90.79 | 0.9483 | 85.66 |
| `TS-ICL-v2` (39M, non commercial) | N/A | N/A | N/A | 0.9551 | 1149.89 |
| `Timestral-5M` (v0.1 baseline) | N/A | N/A | N/A | 0.9096 | 22.37 |

What changed from v0.1 (`0.9096`) to v0.2 (`0.9545`, **+4.49 pts**, pure frozen `Timestral-5M` with zero raw convs):
* **In distribution dual causal encoding** (`encoding_mode="dual_causal"`): runs causal encoding on both forward and time reversed signals instead of forcing a causally pretrained backbone into an out of distribution bidirectional mask.
* **4 shift dense patching** (`shifts=(0, 8, 16, 24)` + short series upsampling to `128`): solves coarse `patch_size = 32` compression on short waveforms (`TwoLeadECG` jumped from `0.7568` to `0.9614` on `5M` pure and `0.9930` on `28M` pure; `FaceFour` hit `1.0000`; `CBF` hit `1.0000`).
* **Training calibrated quantile PPV convolutions** (`QuantileConvFeatureExtractor`) directly on dense `Timestral` embeddings.
* **Honest ablation finding**: `LOOKernelRidgeClassifier` was never selected over linear `LOORidgeClassifier` on exact LOO across all 20 UCR and 8 UEA datasets (`linear` won 100% of the time). On univariate `UCR`, pure frozen `Timestral-5M` (`0.9554`) actually outperformed hybrid (`0.9504`), confirming the foundation model representations carried the gain.

<details>
<summary>Expand per dataset UCR results (all 20 datasets)</summary>

| Dataset | `Timestral-5M` (pure) | `MiniROCKET` | `Timestral-28M` (pure) | `timestral-ops-28M` (hyb) | `timestral-ops-5M` (hyb) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ArrowHead | 0.8857 | 0.8514 | 0.8343 | 0.8629 | 0.9143 |
| Beef | 0.9333 | 0.8333 | 0.9667 | 0.9000 | 0.8333 |
| CBF | 1.0000 | 0.9989 | 1.0000 | 1.0000 | 1.0000 |
| Coffee | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| ECG200 | 0.9100 | 0.9100 | 0.9200 | 0.9000 | 0.9000 |
| ECG5000 | 0.9471 | 0.9440 | 0.9489 | 0.9496 | 0.9471 |
| FaceFour | 1.0000 | 0.9886 | 0.9773 | 0.9545 | 0.9545 |
| FordA | 0.9455 | 0.9508 | 0.9545 | 0.9273 | 0.9508 |
| GunPoint | 0.9933 | 0.9933 | 1.0000 | 1.0000 | 0.9933 |
| ItalyPowerDemand | 0.9670 | 0.9640 | 0.9650 | 0.9660 | 0.9660 |
| Lightning7 | 0.8082 | 0.8082 | 0.8082 | 0.7945 | 0.8082 |
| MoteStrain | 0.9353 | 0.9257 | 0.9313 | 0.9505 | 0.9433 |
| OliveOil | 0.9000 | 0.9333 | 0.8000 | 0.8667 | 0.8667 |
| Plane | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Strawberry | 0.9757 | 0.9838 | 0.9703 | 0.9757 | 0.9757 |
| SwedishLeaf | 0.9552 | 0.9696 | 0.9632 | 0.9744 | 0.9616 |
| SyntheticControl | 0.9933 | 0.9833 | 0.9900 | 0.9933 | 0.9967 |
| Trace | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| TwoLeadECG | 0.9614 | 0.9982 | 0.9930 | 0.9991 | 0.9991 |
| Wafer | 0.9979 | 0.9994 | 0.9989 | 0.9989 | 0.9979 |

</details>

### 2. `UEA` Multivariate Classification (All 8 Datasets)

| Model | Mean Acc | Mean Rank | Total Sec |
| :--- | :--- | :--- | :--- |
| **`timestral-ops-5M` (v0.2 hybrid)** | **0.9613** | **2.125** | 41.02 |
| `timestral-ops-28M` (v0.2 hybrid) | 0.9582 | 3.000 | 60.85 |
| `Timestral-28M` (v0.2 pure) | 0.9563 | 3.250 | 42.98 |
| `Timestral-5M` (v0.2 pure) | 0.9551 | 3.125 | 26.36 |
| `MiniROCKET` | 0.9551 | 3.500 | **18.18** |

Every single `timestral-ops` v0.2 configuration matched or beat `MiniROCKET` on mean accuracy and mean rank across all 8 multivariate benchmarks (up from `0.9023` / `0.9138` in v0.1).

<details>
<summary>Expand per dataset UEA multivariate results (8 datasets)</summary>

| Dataset | `timestral-ops-5M` (hyb) | `timestral-ops-28M` (hyb) | `Timestral-28M` (pure) | `Timestral-5M` (pure) | `MiniROCKET` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ArticularyWordRecognition | 0.9933 | 0.9933 | 0.9933 | 0.9933 | 0.9933 |
| BasicMotions | 1.0000 | 1.0000 | 1.0000 | 0.9750 | 1.0000 |
| ERing | 0.9926 | 0.9889 | 0.9852 | 0.9926 | 0.9815 |
| Epilepsy | 1.0000 | 1.0000 | 1.0000 | 0.9928 | 1.0000 |
| Libras | 0.9333 | 0.9333 | 0.9278 | 0.9389 | 0.9111 |
| NATOPS | 0.8944 | 0.8889 | 0.8889 | 0.8944 | 0.9222 |
| RacketSports | 0.9145 | 0.9079 | 0.9145 | 0.8947 | 0.9013 |
| UWaveGestureLibrary | 0.9625 | 0.9531 | 0.9406 | 0.9594 | 0.9312 |

</details>

### 3. Full `ETT` Imputation Mean (`ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`)

Strict chronological split (75% train, 25% held out test; `404` training windows and `68` held out test windows across all four datasets).

| Method | Block Len | MAE | RMSE | Pinball | 80% Cov |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Linear Interpolation | 16 | 1.5728 | 2.1992 | N/A | N/A |
| Timestral-5M Forward | 16 | 1.6086 | 2.2838 | 0.5578 | 71.0% |
| **timestral-ops (5M Bidir, zero shot)** | **16** | **0.8973** | **1.3699** | **0.3177** | **78.3%** |
| Timestral-5M Bidir LoRA (404 wins, 8 ep) | 16 | 2.0380 | 2.7683 | 0.7382 | 76.6% |
| TS-ICL-v2 (39M, non commercial) | 16 | 0.7345 | 1.2331 | 0.2373 | 80.2% |
| Linear Interpolation | 32 | 1.7485 | 2.4084 | N/A | N/A |
| Timestral-5M Forward | 32 | 1.7132 | 2.4562 | 0.6193 | 78.0% |
| **timestral-ops (5M Bidir, zero shot)** | **32** | **1.1994** | **1.7148** | **0.4206** | **80.9%** |
| Timestral-5M Bidir LoRA (404 wins, 8 ep) | 32 | 2.3576 | 3.0936 | 0.8280 | 72.3% |
| TS-ICL-v2 (39M, non commercial) | 32 | 1.0168 | 1.4965 | 0.3304 | 77.5% |
| Linear Interpolation | 64 | 2.2175 | 2.9805 | N/A | N/A |
| Timestral-5M Forward | 64 | 2.4123 | 3.2345 | 0.8439 | 81.7% |
| **timestral-ops (5M Bidir, zero shot)** | **64** | **1.6827** | **2.2939** | **0.5947** | **81.6%** |
| Timestral-5M Bidir LoRA (404 wins, 8 ep) | 64 | 3.0222 | 3.8446 | 1.0622 | 66.9% |
| TS-ICL-v2 (39M, non commercial) | 64 | 1.6355 | 2.2992 | 0.5490 | 78.6% |

Key findings:
* Zero shot bidirectional fusion (`TimestralImputer`) cuts MAE by **44%** at 16 steps (`1.6086` to `0.8973`), **30%** at 32 steps (`1.7132` to `1.1994`), and **30%** at 64 steps (`2.4123` to `1.6827`) versus forward only `Timestral-5M`.
* On 64 step gaps across all 4 `ETT` datasets, zero shot Apache 2.0 `Timestral-5M` (5M parameters) matches non commercial `TS-ICL-v2` (39M) on RMSE (`2.2939` vs `2.2992`) with calibrated `81.6%` coverage.
* **Honest negative finding on `BidirectionalTimestralLoRA`**: Switching a causally pretrained `Timestral-5M` backbone into single pass bidirectional attention disrupts its pretrained attention prior; 8 epochs of rank 8 LoRA on 404 windows (`epoch pinball loss: 1.0402 -> 0.8846`) did not recover zero shot dual pass fusion accuracy.

## Real World Industrial Validation (Apple M4 CPU, Zero Training)

Built alongside [Cheesestral](https://github.com/GabrielRw/Cheesestral), an offline cold storage and cheese cave monitoring engine powered by `Timestral`.

### Multivariate Door Opening Classification (Strict Chronological Split at `2024-09-06`)

6 real channels (`SENSOR01`, `SENSOR02`, and `SENSOR04` temperature and humidity from the University of Hohenheim cold storage room at 1 minute resolution, 32 minute windows; `train = 30 pos / 30 neg`, `test = 22 pos / 22 neg`, zero temporal leakage across days).

| Version / Model | Mode | Test Acc | Bal Acc | Sec (CPU) |
| :--- | :--- | :--- | :--- | :--- |
| Raw Summary Stats + LOO Ridge | stats | 0.7273 | 0.7273 | 0.01 |
| `Timestral-5M` (v0.1 bidir mask) | combined | 0.8636 | 0.8636 | 0.10 |
| `Timestral-28M` (v0.1 bidir mask) | combined | 0.8636 | 0.8636 | 0.18 |
| **`Timestral-5M` (v0.2 pure)** | `combined:linear` | **0.9545** | **0.9545** | 2.56 |
| **`timestral-ops-5M` (v0.2 hybrid)** | `hybrid_combined:linear` | **0.9773** | **0.9773** | 3.54 |
| **`Timestral-28M` (v0.2 pure)** | `combined:linear` | **0.9773** | **0.9773** | 7.08 |
| **`timestral-ops-28M` (v0.2 hybrid)** | `hybrid_combined:linear` | **0.9773** | **0.9773** | 11.19 |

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

## Installation

Because `mistralai/timestral` is distributed from GitHub rather than PyPI, install it first, then install `timestral-ops`:

```bash
pip install "git+https://github.com/mistralai/timestral.git"
pip install timestral-ops
# Or install directly from GitHub source with benchmark and test extras:
pip install -e ".[benchmarks,dev]"
```

Requires Python 3.10+ and `mistralai/timestral` (installed automatically).

## Quickstart

### Few Shot Classification (v0.2 Default: Dual Causal Dense + Quantile PPV)

```python
from timestral_ops import TimestralClassifier

clf = TimestralClassifier.from_pretrained(
    "mistralai/Timestral-5M",
    device="cuda",
    encoding_mode="dual_causal",
    shifts=(0, 8, 16, 24),
    feature_preset="pure",  # or "hybrid" for multivariate tasks
    head="auto",
)
result = clf.classify(X_train, y_train, X_test)
print(result.selected_mode, result.loo_scores)
```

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

### Dense Dual Causal Frozen Embeddings

```python
import numpy as np
from timestral_ops import TimestralEncoder

encoder = TimestralEncoder.from_pretrained("mistralai/Timestral-5M", device="cpu")
x = np.random.randn(4, 2, 128).astype(np.float32)
x[0, 1, 32:48] = np.nan

layers, valid = encoder.encode_dense(x, encoding_mode="dual_causal", shifts=(0, 8, 16, 24))
```

## Honest Limitations

* **Fixed patch grid vs continuous neural field encoders**: `Timestral` uses discrete patches (`patch_size = 32`). Multi shift dense patching closes the gap on short regular sequences, but truly asynchronous sub patch timestamps still favor continuous Perceiver style models like `EDF-Lab/ts-icl`.
* **Small data LoRA vs dual pass fusion**: Single pass `BidirectionalTimestralLoRA` trained on 404 ETT windows underperformed zero shot dual pass fusion. Keep bidirectional inference on `TimestralImputer` unless fine tuning on a much larger multi domain corpus.
* **Larger checkpoints**: `Timestral-123M` and `Timestral-209M` have not yet been evaluated on UCR, UEA, and ETT.

## Hugging Face Space Demo

An instant static showcase is live at **[https://huggingface.co/spaces/GabrielRw/timestral-ops](https://huggingface.co/spaces/GabrielRw/timestral-ops)** (`spaces/timestral-ops-static/`), tagging `mistralai/Timestral-5M` and `mistralai/Timestral-28M` directly on Mistral's official model cards. A full Gradio 5 app supporting custom CSV uploads lives in `spaces/timestral-ops-demo/` for local or Hugging Face PRO deployments.

## License

Apache License 2.0. See [LICENSE](LICENSE) for full terms. Builds exclusively on `mistralai/timestral` (Apache 2.0 code, Modified MIT weights) and does not bundle code or weights from `EDF-Lab/ts-icl`.
