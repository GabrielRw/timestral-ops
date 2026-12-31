"""Tests for the standalone Hugging Face Space in spaces/timestral-ops-demo."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SPACE_DIR = Path(__file__).resolve().parents[1] / "spaces" / "timestral-ops-demo"


def _load_space_module():
    spec = importlib.util.spec_from_file_location("timestral_ops_space_app", SPACE_DIR / "app.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_space_metadata_and_cc_by_data_bundle() -> None:
    readme = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    assert "sdk: gradio" in readme
    assert "license: apache-2.0" in readme
    assert "mistralai/Timestral-5M" in readme
    assert "mistralai/Timestral-28M" in readme

    data_files = sorted(p.name for p in (SPACE_DIR / "data").iterdir() if p.is_file())
    assert data_files == [
        "ahu03_sample.csv",
        "hohenheim_doors_split.npz",
        "hohenheim_sample.csv",
    ]
    total_bytes = sum(p.stat().st_size for p in (SPACE_DIR / "data").iterdir() if p.is_file())
    assert total_bytes < 300 * 1024

    assert (SPACE_DIR / "assets" / "timestral_ops_logo.svg").exists()
    assert (SPACE_DIR / "assets" / "benchmarks_a100.svg").exists()


def test_parse_uploaded_csv_french_decimal_and_size_limit() -> None:
    mod = _load_space_module()
    lines = ["Date/Heure;Température (°C)"] + [
        f"01/09/2024 00:{i % 60:02d};{12.0 + (i % 7) * 0.2:.1f}".replace(".", ",")
        for i in range(80)
    ]
    raw = "\n".join(lines).encode("cp1252")
    arr, col = mod.parse_uploaded_csv(raw)
    assert len(arr) == 80
    assert "Température" in col
    assert abs(float(arr[0]) - 12.0) < 1e-4

    with pytest.raises(ValueError, match="5 MB"):
        mod.parse_uploaded_csv(b"x" * (mod.MAX_UPLOAD_BYTES + 1))


def test_space_imputation_and_classification_with_cached_5m() -> None:
    mod = _load_space_module()
    try:
        svg_ahu, md_ahu = mod.run_imputation_demo(
            mod.PRESET_AHU03,
            None,
            "",
            "mistralai/Timestral-5M",
            32,
            45,
            local_files_only=True,
        )
    except Exception as exc:
        pytest.skip(f"Cached Timestral-5M weights unavailable: {exc}")

    assert "<svg" in svg_ahu
    assert "Bidirectional (`timestral-ops`)" in md_ahu
    assert "MAE reduction" in md_ahu

    # Parse Linear and Bidirectional MAE to verify bidirectional beats linear on AHU03.
    lin_mae = float(md_ahu.split("| Linear Interpolation | ")[1].split(" |")[0])
    bid_mae = float(md_ahu.split("| **Bidirectional (`timestral-ops`)** | **")[1].split("** |")[0])
    assert bid_mae < lin_mae

    svg_cave, md_cave = mod.run_imputation_demo(
        mod.PRESET_CAVE_SYNTH,
        None,
        "",
        "mistralai/Timestral-5M",
        32,
        45,
        local_files_only=True,
    )
    assert "<svg" in svg_cave
    assert "Synthetic 12 C aging cave" in md_cave

    svg_clf, md_clf = mod.run_classification_demo(
        "mistralai/Timestral-5M",
        "pure",
        100,
        local_files_only=True,
    )
    assert "<svg" in svg_clf
    assert "Confusion Matrix" in svg_clf
    bal_acc_str = md_clf.split("| **`timestral-ops` v0.2 (pure)** | **")[1].split("%** | **")[1].split("%**")[0]
    assert float(bal_acc_str) >= 90.0
