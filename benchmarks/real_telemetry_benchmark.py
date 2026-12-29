"""Real world telemetry benchmarks for timestral-ops (imputation and classification)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

# Allow running directly as a script from any working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from imputation_benchmark import run_benchmark as run_imputation_benchmark  # noqa: E402

from timestral_ops.classifier import LOORidgeClassifier, TimestralClassifier  # noqa: E402


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    classes = np.unique(y_true)
    recalls = []
    for c in classes:
        mask = y_true == c
        if np.any(mask):
            recalls.append(float(np.mean(y_pred[mask] == c)))
    return float(np.mean(recalls)) if recalls else 0.0


def _raw_summary_features(x: np.ndarray) -> np.ndarray:
    """Compute simple per channel summary features (mean, std, min, max, delta)."""
    b, v, _ = x.shape
    feats = np.zeros((b, v * 5), dtype=np.float32)
    for bi in range(b):
        for vi in range(v):
            row = x[bi, vi]
            finite = row[np.isfinite(row)]
            if len(finite) == 0:
                continue
            off = vi * 5
            feats[bi, off + 0] = float(np.mean(finite))
            feats[bi, off + 1] = float(np.std(finite))
            feats[bi, off + 2] = float(np.min(finite))
            feats[bi, off + 3] = float(np.max(finite))
            feats[bi, off + 4] = float(finite[-1] - finite[0])
    return feats


def _load_hohenheim_multivariate(data_root: Path) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Load SENSOR01, SENSOR02, and SENSOR04 resampled to 1 minute means."""
    base = data_root / "zenodo_cold_storage"
    frames: list[pd.DataFrame] = []
    for sensor in ("SENSOR01", "SENSOR02", "SENSOR04"):
        path = base / f"{sensor}_preprocessed.csv"
        df = pd.read_csv(path, sep=";")
        ts = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str), dayfirst=True, errors="coerce")
        sub = pd.DataFrame(
            {
                f"{sensor}_temp": pd.to_numeric(df["Temperature"], errors="coerce").to_numpy(dtype=np.float64),
                f"{sensor}_rh": pd.to_numeric(df["Humidity"], errors="coerce").to_numpy(dtype=np.float64),
            },
            index=ts,
        )
        sub = sub[sub.index.notna()].sort_index()
        sub_1m = sub.resample("1min").mean()
        frames.append(sub_1m)

    merged = pd.concat(frames, axis=1).sort_index()

    actions = pd.read_csv(base / "experiment_actions.csv", sep=";")
    action_ts = pd.to_datetime(
        actions["Date"].astype(str) + " " + actions["Start Time"].astype(str),
        errors="coerce",
    )
    all_actions_idx = pd.DatetimeIndex(action_ts[action_ts.notna()].sort_values())
    return merged, all_actions_idx


def build_hohenheim_door_dataset(
    data_root: Path,
    window_minutes: int = 32,
    pre_minutes: int = 10,
    min_finite_frac: float = 0.70,
    split_date: str = "2024-09-06",
) -> dict:
    """Build a strict chronological train/test dataset for door opening events."""
    merged, all_actions = _load_hohenheim_multivariate(data_root)
    base = data_root / "zenodo_cold_storage"
    actions = pd.read_csv(base / "experiment_actions.csv", sep=";")
    door_rows = actions[actions["Action"].astype(str).str.strip() == "Door opened"].copy()
    door_ts = pd.to_datetime(
        door_rows["Date"].astype(str) + " " + door_rows["Start Time"].astype(str),
        errors="coerce",
    )
    door_ts = door_ts[door_ts.notna()].sort_values().tolist()

    pos_windows: list[tuple[pd.Timestamp, np.ndarray]] = []
    last_kept: pd.Timestamp | None = None
    for ts in door_ts:
        if last_kept is not None and (ts - last_kept) < pd.Timedelta(minutes=15):
            continue
        start = ts - pd.Timedelta(minutes=pre_minutes)
        end = start + pd.Timedelta(minutes=window_minutes - 1)
        win_df = merged.loc[start:end]
        if len(win_df) != window_minutes:
            continue
        arr = win_df.to_numpy(dtype=np.float32).T  # (6, 32)
        if float(np.isfinite(arr).mean()) < min_finite_frac:
            continue
        pos_windows.append((ts, arr))
        last_kept = ts

    # Candidate quiet negative windows at least 30 minutes away from every action
    neg_windows: list[tuple[pd.Timestamp, np.ndarray]] = []
    min_gap = pd.Timedelta(minutes=30)
    all_actions_ns = np.array([int(t.as_unit("ns").value) for t in all_actions], dtype=np.int64)
    min_gap_ns = int(min_gap.as_unit("ns").value)

    idx_min = merged.index.min().ceil("1min")
    idx_max = merged.index.max().floor("1min")
    active_dates = {ts.date() for ts, _ in pos_windows}

    cur = idx_min
    while cur + pd.Timedelta(minutes=window_minutes - 1) <= idx_max:
        win_end = cur + pd.Timedelta(minutes=window_minutes - 1)
        if cur.date() in active_dates:
            start_ns = int(cur.as_unit("ns").value)
            end_ns = int(win_end.as_unit("ns").value)
            # Distance from [start_ns, end_ns] to every action timestamp
            before = all_actions_ns < (start_ns - min_gap_ns)
            after = all_actions_ns > (end_ns + min_gap_ns)
            if bool(np.all(before | after)):
                win_df = merged.loc[cur:win_end]
                if len(win_df) == window_minutes:
                    arr = win_df.to_numpy(dtype=np.float32).T
                    if float(np.isfinite(arr).mean()) >= min_finite_frac:
                        neg_windows.append((cur, arr))
                        cur = cur + pd.Timedelta(minutes=window_minutes)
                        continue
        cur = cur + pd.Timedelta(minutes=16)

    # Balance negatives per day roughly matching positives on the same chronological side
    cutoff = pd.Timestamp(split_date)
    pos_train = [(t, a) for t, a in pos_windows if t < cutoff]
    pos_test = [(t, a) for t, a in pos_windows if t >= cutoff]
    neg_train_all = [(t, a) for t, a in neg_windows if t < cutoff]
    neg_test_all = [(t, a) for t, a in neg_windows if t >= cutoff]

    def _subsample(items: list[tuple[pd.Timestamp, np.ndarray]], target_n: int) -> list[tuple[pd.Timestamp, np.ndarray]]:
        if len(items) <= target_n:
            return items
        pick = np.linspace(0, len(items) - 1, target_n, dtype=int)
        return [items[i] for i in pick]

    neg_train = _subsample(neg_train_all, len(pos_train))
    neg_test = _subsample(neg_test_all, len(pos_test))

    x_train = np.stack([a for _, a in pos_train + neg_train], axis=0)
    y_train = np.asarray([1] * len(pos_train) + [0] * len(neg_train), dtype=np.int64)
    x_test = np.stack([a for _, a in pos_test + neg_test], axis=0)
    y_test = np.asarray([1] * len(pos_test) + [0] * len(neg_test), dtype=np.int64)

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "meta": {
            "split_date": split_date,
            "train_pos": len(pos_train),
            "train_neg": len(neg_train),
            "test_pos": len(pos_test),
            "test_neg": len(neg_test),
            "neg_pool_train": len(neg_train_all),
            "neg_pool_test": len(neg_test_all),
            "channels": list(merged.columns),
        },
    }


def _format_imp_table(rows: Sequence[dict]) -> str:
    header = "| Site | Model | Method | Block Len | MAE | RMSE | Pinball | 80% Cov | Width | Sec |"
    sep = "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |"
    lines = [header, sep]
    for r in rows:
        pb = f"{r['pinball']:.4f}" if r.get("pinball") is not None else "N/A"
        cov = f"{100.0 * r['cov80']:.1f}%" if r.get("cov80") is not None else "N/A"
        wid = f"{r['width80']:.4f}" if r.get("width80") is not None else "N/A"
        lines.append(
            f"| {r['site']} | {r['model']} | {r['method']} | {r['block_len']} "
            f"| {r['mae']:.4f} | {r['rmse']:.4f} | {pb} | {cov} | {wid} | {r['elapsed_s']:.2f} |"
        )
    return "\n".join(lines)


def _format_cls_table(rows: Sequence[dict]) -> str:
    header = "| Model | Mode | LOO Acc | Test Acc | Bal Acc | Sec |"
    sep = "| :--- | :--- | :--- | :--- | :--- | :--- |"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['selected_mode']} | {r['loo_accuracy']:.4f} "
            f"| {r['test_accuracy']:.4f} | {r['balanced_accuracy']:.4f} | {r['elapsed_s']:.2f} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run real telemetry imputation and classification benchmarks.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["mistralai/Timestral-5M", "mistralai/Timestral-28M"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--block-len", type=int, default=32)
    parser.add_argument("--n-windows", type=int, default=6)
    parser.add_argument("--length", type=int, default=320)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    sites = [
        {
            "site": "cheese-factory-wip",
            "csv": args.data_root / "cheese_factory" / "SensorData_1min_202108022132.csv",
            "column": "WIP_temp",
            "downsample": 15,
        },
        {
            "site": "hohenheim-cold-room",
            "csv": args.data_root / "zenodo_cold_storage" / "SENSOR04_preprocessed.csv",
            "column": "Temperature",
            "downsample": 180,
        },
        {
            "site": "hospital-ahu03",
            "csv": args.data_root / "zenodo_hvac" / "ahu03_binned_240.csv",
            "column": "fresh_temp",
            "downsample": 1,
        },
    ]

    imp_rows: list[dict] = []
    for model_id in args.models:
        short_model = model_id.split("/")[-1]
        for site_cfg in sites:
            site_rows = run_imputation_benchmark(
                model_id=model_id,
                device=args.device,
                block_lengths=(args.block_len,),
                n_series=args.n_windows,
                length=args.length,
                csv_path=site_cfg["csv"],
                column=site_cfg["column"],
                downsample=site_cfg["downsample"],
                local_files_only=args.local_files_only,
            )
            for row in site_rows:
                if row["method"] == "Linear Interpolation" and model_id != args.models[0]:
                    continue
                row["site"] = site_cfg["site"]
                row["model"] = "Baseline" if row["method"] == "Linear Interpolation" else short_model
                imp_rows.append(row)

    print("\n### Real World Masked Block Imputation (block_len=%d, n_windows=%d, length=%d)\n" % (args.block_len, args.n_windows, args.length))
    print(_format_imp_table(imp_rows))

    # Hohenheim real world multivariate Door Opening classification
    ds = build_hohenheim_door_dataset(args.data_root)
    meta = ds["meta"]
    print("\n### Hohenheim Multivariate Door Opening Classification\n")
    print(
        f"Chronological split at {meta['split_date']}: "
        f"train={meta['train_pos']} pos / {meta['train_neg']} neg (neg pool {meta['neg_pool_train']}), "
        f"test={meta['test_pos']} pos / {meta['test_neg']} neg (neg pool {meta['neg_pool_test']}), "
        f"channels={meta['channels']}\n"
    )

    cls_rows: list[dict] = []
    # Baseline: raw summary statistics + exact LOO Ridge
    t0 = time.perf_counter()
    f_tr = _raw_summary_features(ds["x_train"])
    f_te = _raw_summary_features(ds["x_test"])
    base_clf = LOORidgeClassifier()
    base_clf.fit(f_tr, ds["y_train"])
    base_preds = base_clf.predict(f_te)
    dt = time.perf_counter() - t0
    cls_rows.append(
        {
            "model": "Raw Summary Stats + LOO Ridge",
            "selected_mode": "stats",
            "loo_accuracy": float(base_clf.loo_accuracy_ or 0.0),
            "test_accuracy": float(np.mean(base_preds == ds["y_test"])),
            "balanced_accuracy": _balanced_accuracy(ds["y_test"], base_preds),
            "elapsed_s": dt,
        }
    )

    for model_id in args.models:
        short_model = model_id.split("/")[-1]
        clf = TimestralClassifier.from_pretrained(
            path_or_repo_id=model_id,
            device=args.device,
            local_files_only=args.local_files_only,
            representation_mode="auto",
            bidirectional=True,
            use_random_conv=True,
        )
        t0 = time.perf_counter()
        res = clf.classify(ds["x_train"], ds["y_train"], ds["x_test"])
        dt = time.perf_counter() - t0
        cls_rows.append(
            {
                "model": short_model,
                "selected_mode": res.selected_mode,
                "loo_accuracy": float(res.loo_scores[res.selected_mode]["loo_accuracy"]),
                "test_accuracy": float(np.mean(res.predictions == ds["y_test"])),
                "balanced_accuracy": _balanced_accuracy(ds["y_test"], res.predictions),
                "loo_scores": res.loo_scores,
                "elapsed_s": dt,
            }
        )

    print(_format_cls_table(cls_rows))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"imputation": imp_rows, "classification_meta": meta, "classification": cls_rows}
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
