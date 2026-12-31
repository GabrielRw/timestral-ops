---
title: timestral-ops
emoji: ⏳
colorFrom: yellow
colorTo: red
sdk: static
app_file: index.html
license: apache-2.0
short_description: Imputation and classification for Mistral Timestral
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

# timestral-ops Interactive Showcase

Instant static showcase of [`timestral-ops`](https://github.com/GabrielRw/timestral-ops) running on unmodified **Mistral Timestral** checkpoints (`mistralai/Timestral-5M` and `mistralai/Timestral-28M`, Modified MIT weights) under Apache 2.0 code.

## Explore Directly in Your Browser

1. **Bidirectional Outage Imputation**: Switch between real `Hospital AHU03` HVAC telemetry, real `Hohenheim Cold Storage` temperature logs, and a synthetic cheese aging cave (`12 C` with `5 h` defrost cycle). Compare **Linear Interpolation**, **Forward Only `Timestral`**, and **Bidirectional `timestral-ops`** across `16`, `32`, and `64` step gaps with P10 to P90 uncertainty bands and MAE metrics.
2. **Few Shot Event Classification (v0.2)**: Inspect real Hohenheim cold storage door opening detection (`2024 09 06` strict chronological split, 6 multivariate channels) across `Timestral-5M` and `Timestral-28M`, `pure` vs `hybrid` presets, and `25%`, `50%`, and `100%` training pools.
3. **Verified A100 Benchmarks**: Full `UCR` 20 (`95.54%`, #1 vs `MiniROCKET` `95.18%`), `UCR_18` (`95.45%` in `73.8 s`, **15.6x faster** than non commercial `TS-ICL-v2`), `UEA` 8 multivariate (`96.13%`, #1), and `ETT` imputation results.

To run interactive custom CSV uploads on CPU or GPU, open the [Google Colab notebook](https://colab.research.google.com/github/GabrielRw/timestral-ops/blob/main/notebooks/colab_benchmarks.ipynb) or launch the bundled Gradio app locally from `spaces/timestral-ops-demo/` inside the GitHub repository.

## Data Sources and Attribution

All bundled real world telemetry outputs are derived from CC BY 4.0 datasets (zero GPL files):

* **Hohenheim Cold Storage Room**: Henrichs, Stoll, and Krupitzer (2025), Zenodo record `15130001` (`https://zenodo.org/records/15130001`), DOI `10.5281/zenodo.15130001`, CC BY 4.0.
* **Hospital AHU03 Validation Unit**: Zenodo record `23401404` (`https://zenodo.org/records/23401404`), DOI `10.5281/zenodo.23401404`, CC BY 4.0.

## Links

* GitHub library: [GabrielRw/timestral-ops](https://github.com/GabrielRw/timestral-ops)
* Flagship creamery app: [GabrielRw/Cheesestral](https://github.com/GabrielRw/Cheesestral)
* Base models: [Mistral Timestral collection](https://huggingface.co/collections/mistralai/timestral)
