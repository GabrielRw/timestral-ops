---
title: timestral-ops
emoji: ⏳
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 5.9.1
python_version: "3.12"
app_file: app.py
license: apache-2.0
short_description: Zero shot imputation and few shot classification for Mistral Timestral
models:
  - mistralai/Timestral-5M
  - mistralai/Timestral-28M
tags:
  - time-series
  - forecasting
  - imputation
  - classification
  - mistral
  - timestral
  - edge-ai
pinned: false
---

# timestral-ops Interactive Space

Interactive CPU demo of [`timestral-ops`](https://github.com/GabrielRw/timestral-ops) running directly on unmodified **Mistral Timestral** checkpoints (`mistralai/Timestral-5M` and `mistralai/Timestral-28M`, Modified MIT weights) under Apache 2.0 code.

## What You Can Test

1. **Bidirectional Outage Imputation**: Mask a contiguous gap inside real HVAC or cold storage telemetry (or upload your own CSV up to `5 MB`) and compare Linear Interpolation, Forward only `Timestral`, and Zero Shot Bidirectional `timestral-ops` side by side with P10 to P90 uncertainty bands and MAE.
2. **Few Shot Event Classification (v0.2)**: Run frozen `Timestral` dual causal dense embeddings with 4 shift patching (`shifts=(0, 8, 16, 24)`) and exact closed form SVD Leave One Out Ridge on the real Hohenheim cold storage door opening dataset (`2024 09 06` strict chronological split, 6 channels, zero temporal leakage). Adjust the training fraction (`25%`, `50%`, `100%`) to test ultra few shot learning on CPU.
3. **Verified A100 Benchmarks**: Full `UCR` 20 (`95.54%`, #1 vs `MiniROCKET` `95.18%`), `UCR_18` (`95.45%` in `73.8 s`, **15.6x faster** than non commercial `TS-ICL-v2`), `UEA` 8 multivariate (`96.13%`, #1), and `ETT` imputation summaries.

## Data Sources and Attribution

All bundled real world telemetry slices are CC BY 4.0 and contain zero GPL files:

* **Hohenheim Cold Storage Room** (`hohenheim_sample.csv`, `hohenheim_doors_split.npz`): Henrichs, Stoll, and Krupitzer (2025), Zenodo record `15130001` (`https://zenodo.org/records/15130001`), DOI `10.5281/zenodo.15130001`, CC BY 4.0.
* **Hospital AHU03 Validation Unit** (`ahu03_sample.csv`): Zenodo record `23401404` (`https://zenodo.org/records/23401404`), DOI `10.5281/zenodo.23401404`, CC BY 4.0.

## Links

* Library repository: [GabrielRw/timestral-ops](https://github.com/GabrielRw/timestral-ops)
* Flagship creamery application: [GabrielRw/Cheesestral](https://github.com/GabrielRw/Cheesestral)
* Base models: [Mistral Timestral collection](https://huggingface.co/collections/mistralai/timestral)
