"""Reproducible UCR (univariate) and UEA (multivariate) benchmarks for Timestral."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from timestral_ops.classifier import TimestralClassifier

DEFAULT_UCR_DATASETS = [
    "GunPoint",
    "Coffee",
    "ECG200",
    "ECG5000",
    "FordA",
    "Wafer",
    "ItalyPowerDemand",
    "TwoLeadECG",
    "SyntheticControl",
    "Trace",
    "ArrowHead",
    "Plane",
    "Beef",
    "MoteStrain",
    "SwedishLeaf",
    "Strawberry",
    "CBF",
    "FaceFour",
    "Lightning7",
    "OliveOil",
]

DEFAULT_UEA_DATASETS = [
    "BasicMotions",
    "Epilepsy",
    "NATOPS",
    "RacketSports",
    "ArticularyWordRecognition",
    "ERing",
    "Libras",
    "UWaveGestureLibrary",
]


def _load_archive_dataset(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        from aeon.datasets import load_classification
    except ImportError as exc:
        raise SystemExit(
            "The 'aeon' package is required for UCR and UEA benchmarks. "
            "Install it with: pip install 'timestral-ops[benchmarks]'"
        ) from exc

    x_train, y_train = load_classification(name, split="train", return_metadata=False)
    x_test, y_test = load_classification(name, split="test", return_metadata=False)
    return (
        np.asarray(x_train, dtype=np.float32),
        np.asarray(y_train),
        np.asarray(x_test, dtype=np.float32),
        np.asarray(y_test),
    )


def _format_markdown_table(rows: Sequence[dict]) -> str:
    header = "| Suite | Model | Dataset | Train / Test | Mode | LOO Acc | Test Acc | Seconds |"
    sep = "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |"
    lines = [header, sep]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['suite']} | {r['model']} | {r['dataset']} | ERR | ERR | N/A | N/A | 0.00 |")
            continue
        lines.append(
            f"| {r['suite']} | {r['model']} | {r['dataset']} | {r['n_train']} / {r['n_test']} "
            f"| {r['selected_mode']} | {r['loo_accuracy']:.4f} "
            f"| {r['test_accuracy']:.4f} | {r['elapsed_s']:.2f} |"
        )
    return "\n".join(lines)


def _resolve_suite_datasets(suite: str, explicit: Sequence[str] | None) -> list[tuple[str, str]]:
    if explicit:
        label = suite if suite in ("ucr", "uea") else "custom"
        return [(label, ds) for ds in explicit]
    pairs: list[tuple[str, str]] = []
    if suite in ("ucr", "both"):
        pairs.extend(("ucr", ds) for ds in DEFAULT_UCR_DATASETS)
    if suite in ("uea", "both"):
        pairs.extend(("uea", ds) for ds in DEFAULT_UEA_DATASETS)
    return pairs


def run_benchmark(
    models: Sequence[str],
    datasets: Sequence[str] | None = None,
    suite: str = "ucr",
    mode: str = "auto",
    device: str = "cpu",
    bidirectional: bool = True,
    use_random_conv: bool = True,
    batch_size: int = 32,
    local_files_only: bool = False,
) -> list[dict]:
    suite_pairs = _resolve_suite_datasets(suite, datasets)
    results: list[dict] = []
    for model_id in models:
        clf = TimestralClassifier.from_pretrained(
            path_or_repo_id=model_id,
            device=device,
            local_files_only=local_files_only,
            representation_mode=mode,
            bidirectional=bidirectional,
            use_random_conv=use_random_conv,
            batch_size=batch_size,
        )
        for suite_name, ds_name in suite_pairs:
            try:
                x_train, y_train, x_test, y_test = _load_archive_dataset(ds_name)
                t0 = time.perf_counter()
                res = clf.classify(x_train, y_train, x_test)
                elapsed = time.perf_counter() - t0
                test_acc = float(np.mean(res.predictions == y_test))
                loo_acc = float(res.loo_scores[res.selected_mode]["loo_accuracy"])
                row = {
                    "suite": suite_name,
                    "model": model_id,
                    "dataset": ds_name,
                    "n_train": int(len(y_train)),
                    "n_test": int(len(y_test)),
                    "mode_requested": mode,
                    "selected_mode": res.selected_mode,
                    "loo_accuracy": loo_acc,
                    "test_accuracy": test_acc,
                    "loo_scores": res.loo_scores,
                    "elapsed_s": elapsed,
                }
                print(
                    f"[{suite_name}][{model_id}] {ds_name}: acc={test_acc:.4f} "
                    f"(LOO={loo_acc:.4f}, mode={res.selected_mode}, {elapsed:.2f}s)",
                    file=sys.stderr,
                )
            except Exception as exc:
                row = {
                    "suite": suite_name,
                    "model": model_id,
                    "dataset": ds_name,
                    "error": str(exc),
                }
                print(f"[{suite_name}][{model_id}] {ds_name}: SKIPPED ({exc})", file=sys.stderr)
            results.append(row)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark frozen Timestral classification on UCR and UEA archive datasets."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mistralai/Timestral-5M"],
        help="One or more Hugging Face model ids or local directories.",
    )
    parser.add_argument(
        "--suite",
        choices=["ucr", "uea", "both"],
        default="ucr",
        help="Benchmark suite to run when --datasets is omitted.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional explicit list of UCR or UEA dataset names.",
    )
    parser.add_argument("--mode", choices=["auto", "last", "combined"], default="auto")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--causal", action="store_true", help="Use causal instead of bidirectional attention.")
    parser.add_argument("--no-random-conv", action="store_true", help="Disable random 1D convolution features.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    rows = run_benchmark(
        models=args.models,
        datasets=args.datasets,
        suite=args.suite,
        mode=args.mode,
        device=args.device,
        bidirectional=not args.causal,
        use_random_conv=not args.no_random_conv,
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
    )
    print("\n" + _format_markdown_table(rows))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
