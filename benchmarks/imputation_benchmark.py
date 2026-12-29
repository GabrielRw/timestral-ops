"""Masked block probabilistic imputation benchmark for Timestral."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from timestral_ops.imputer import TimestralImputer, _nearest_quantile_index
from timestral_ops.lora import BidirectionalTimestralLoRA, LoRAConfig, generate_synthetic_series


def _linear_interp_fill(series: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = series.copy()
    idx = np.arange(len(series), dtype=np.float64)
    obs = ~mask & np.isfinite(series)
    if obs.any():
        out[mask] = np.interp(idx[mask], idx[obs], series[obs])
    else:
        out[mask] = 0.0
    return out


def _metrics_point(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    diff = truth[mask] - pred[mask]
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    return {"mae": mae, "rmse": rmse}


def _metrics_prob(
    truth: np.ndarray,
    quantiles: np.ndarray,
    mask: np.ndarray,
    levels: tuple[float, ...],
) -> dict[str, float]:
    y = truth[mask][:, None]
    q = quantiles[mask]
    lv = np.asarray(levels, dtype=np.float64)[None, :]
    err = y - q
    pinball = float(np.mean(np.maximum(lv * err, (lv - 1.0) * err)))

    i10 = _nearest_quantile_index(levels, 0.1)
    i90 = _nearest_quantile_index(levels, 0.9)
    cov80 = float(np.mean((y[:, 0] >= q[:, i10]) & (y[:, 0] <= q[:, i90])))
    width80 = float(np.mean(q[:, i90] - q[:, i10]))
    return {"pinball": pinball, "cov80": cov80, "width80": width80}


def _detect_delimiter(csv_path: Path) -> str:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        header = handle.readline()
    return ";" if header.count(";") > header.count(",") else ","


def _block_average(arr: np.ndarray, downsample: int) -> np.ndarray:
    if downsample <= 1:
        return arr
    n_blocks = len(arr) // downsample
    if n_blocks == 0:
        return np.empty(0, dtype=np.float32)
    trimmed = arr[: n_blocks * downsample].reshape(n_blocks, downsample)
    with np.errstate(all="ignore"):
        # Compute mean ignoring NaNs so brief sensor glitches do not erase an entire bin
        counts = np.isfinite(trimmed).sum(axis=1)
        sums = np.where(np.isfinite(trimmed), trimmed, 0.0).sum(axis=1)
        out = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return out.astype(np.float32)


def _load_csv_series(
    csv_path: Path,
    column: str | None,
    max_len: int = 512,
    n_windows: int = 6,
    downsample: int = 1,
    min_finite_frac: float = 0.95,
) -> np.ndarray:
    delimiter = _detect_delimiter(csv_path)
    values: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        target_col = column
        if target_col is None:
            assert reader.fieldnames is not None
            for col in reader.fieldnames:
                if col.lower() not in ("timestamp", "time", "date", "datetime"):
                    target_col = col
                    break
        if target_col is None:
            raise ValueError(f"Could not detect numeric column in {csv_path}")
        for row in reader:
            raw = row.get(target_col, "")
            try:
                val = float(raw)
            except (TypeError, ValueError):
                val = float("nan")
            values.append(val)

    arr = _block_average(np.asarray(values, dtype=np.float32), downsample=max(1, downsample))
    if len(arr) < max_len:
        raise ValueError(
            f"CSV column {target_col!r} has only {len(arr)} rows after downsample={downsample}, need >= {max_len}"
        )

    # Scan candidate non overlapping windows first, then fallback to strided windows
    candidates: list[np.ndarray] = []
    for start in range(0, len(arr) - max_len + 1, max_len):
        win = arr[start : start + max_len]
        if float(np.isfinite(win).mean()) >= min_finite_frac:
            candidates.append(win)

    if len(candidates) < n_windows:
        candidates = []
        stride = max(1, max_len // 4)
        for start in range(0, len(arr) - max_len + 1, stride):
            win = arr[start : start + max_len]
            if float(np.isfinite(win).mean()) >= min_finite_frac:
                candidates.append(win)

    if not candidates:
        raise ValueError(
            f"No windows of length {max_len} met min_finite_frac={min_finite_frac} in {csv_path} ({target_col!r})"
        )

    if len(candidates) > n_windows:
        idx = np.linspace(0, len(candidates) - 1, n_windows, dtype=int)
        selected = [candidates[i] for i in idx]
    else:
        selected = candidates
    return np.stack(selected, axis=0)


def _make_centered_block_mask(series: np.ndarray, block_len: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, t = series.shape
    mask = np.zeros((n, t), dtype=bool)
    margin = max(32, (t - block_len) // 6)
    max_start = max(margin, t - margin - block_len)
    for i in range(n):
        start = int(rng.integers(margin, max_start + 1)) if max_start > margin else margin
        mask[i, start : start + block_len] = True
    return mask & np.isfinite(series)


def _format_markdown_table(rows: Sequence[dict]) -> str:
    header = "| Method | Block Len | MAE | RMSE | Pinball | 80% Cov | Width | Seconds |"
    sep = "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |"
    lines = [header, sep]
    for r in rows:
        pb = f"{r['pinball']:.4f}" if r.get("pinball") is not None else "N/A"
        cov = f"{100.0 * r['cov80']:.1f}%" if r.get("cov80") is not None else "N/A"
        wid = f"{r['width80']:.4f}" if r.get("width80") is not None else "N/A"
        lines.append(
            f"| {r['method']} | {r['block_len']} | {r['mae']:.4f} | {r['rmse']:.4f} "
            f"| {pb} | {cov} | {wid} | {r['elapsed_s']:.2f} |"
        )
    return "\n".join(lines)


def run_benchmark(
    model_id: str = "mistralai/Timestral-5M",
    device: str = "cpu",
    block_lengths: Sequence[int] = (16, 32, 64),
    n_series: int = 8,
    length: int = 320,
    csv_path: Path | None = None,
    column: str | None = None,
    downsample: int = 1,
    lora_weights: Path | None = None,
    local_files_only: bool = False,
    seed: int = 123,
) -> list[dict]:
    if csv_path is not None:
        data = _load_csv_series(csv_path, column=column, max_len=length, n_windows=n_series, downsample=downsample)
    else:
        data = generate_synthetic_series(n_series=n_series, length=length, seed=seed)

    imputer = TimestralImputer.from_pretrained(
        path_or_repo_id=model_id,
        device=device,
        local_files_only=local_files_only,
    )

    lora_model: BidirectionalTimestralLoRA | None = None
    if lora_weights is not None:
        payload = torch.load(lora_weights, map_location="cpu", weights_only=True)
        cfg_dict = payload.get("lora_config", {})
        if "target_modules" in cfg_dict:
            cfg_dict["target_modules"] = tuple(cfg_dict["target_modules"])
        cfg = LoRAConfig(**cfg_dict)
        lora_model = BidirectionalTimestralLoRA.from_pretrained(
            path_or_repo_id=model_id,
            device=device,
            lora_config=cfg,
            local_files_only=local_files_only,
        )
        lora_model.load_lora_weights(lora_weights)
        lora_model.eval()

    rows: list[dict] = []
    for block_len in block_lengths:
        mask = _make_centered_block_mask(data, block_len=block_len, seed=seed + block_len)
        masked_data = data.copy()
        masked_data[mask] = np.nan

        # 1. Linear interpolation baseline
        t0 = time.perf_counter()
        lin_preds = np.stack([_linear_interp_fill(masked_data[i], mask[i]) for i in range(len(data))], axis=0)
        t_lin = time.perf_counter() - t0
        lin_m = _metrics_point(data, lin_preds, mask)
        rows.append(
            {
                "method": "Linear Interpolation",
                "block_len": int(block_len),
                **lin_m,
                "pinball": None,
                "cov80": None,
                "width80": None,
                "elapsed_s": t_lin,
            }
        )

        # 2. Forward only Timestral
        t0 = time.perf_counter()
        fwd_res = imputer.impute(masked_data, direction="forward")
        t_fwd = time.perf_counter() - t0
        fwd_m = _metrics_point(data, fwd_res.filled_median, mask)
        fwd_p = _metrics_prob(data, fwd_res.quantiles, mask, fwd_res.quantile_levels)
        rows.append(
            {
                "method": "Timestral Forward Only",
                "block_len": int(block_len),
                **fwd_m,
                **fwd_p,
                "elapsed_s": t_fwd,
            }
        )

        # 3. Zero shot bidirectional TimestralImputer
        t0 = time.perf_counter()
        bi_res = imputer.impute(masked_data, direction="bidirectional")
        t_bi = time.perf_counter() - t0
        bi_m = _metrics_point(data, bi_res.filled_median, mask)
        bi_p = _metrics_prob(data, bi_res.quantiles, mask, bi_res.quantile_levels)
        rows.append(
            {
                "method": "Timestral Bidirectional",
                "block_len": int(block_len),
                **bi_m,
                **bi_p,
                "elapsed_s": t_bi,
            }
        )

        # 4. Optional BidirectionalTimestralLoRA
        if lora_model is not None:
            t0 = time.perf_counter()
            with torch.inference_mode():
                x_t = torch.from_numpy(np.nan_to_num(data, nan=0.0)).to(device)
                obs_t = torch.from_numpy(np.isfinite(data)).to(device)
                imp_t = torch.from_numpy(mask).to(device)
                q_t = lora_model(x_t, obs_t, imp_t)
            t_lora = time.perf_counter() - t0
            q_np = q_t.detach().cpu().numpy()
            med_idx = lora_model.config.median_index
            lora_med = q_np[..., med_idx]
            lora_m = _metrics_point(data, lora_med, mask)
            lora_p = _metrics_prob(data, q_np, mask, lora_model.quantile_levels)
            rows.append(
                {
                    "method": "Timestral Bidirectional LoRA",
                    "block_len": int(block_len),
                    **lora_m,
                    **lora_p,
                    "elapsed_s": t_lora,
                }
            )

    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Timestral probabilistic imputation.")
    parser.add_argument("--model", default="mistralai/Timestral-5M")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--block-lengths", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument("--n-series", type=int, default=8)
    parser.add_argument("--length", type=int, default=320)
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV file for real telemetry evaluation.")
    parser.add_argument("--column", default=None, help="Optional numeric column name in CSV.")
    parser.add_argument("--downsample", type=int, default=1, help="Block average every N rows before slicing windows.")
    parser.add_argument("--lora-weights", type=Path, default=None, help="Optional saved LoRA adapter checkpoint.")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    rows = run_benchmark(
        model_id=args.model,
        device=args.device,
        block_lengths=args.block_lengths,
        n_series=args.n_series,
        length=args.length,
        csv_path=args.csv,
        column=args.column,
        downsample=args.downsample,
        lora_weights=args.lora_weights,
        local_files_only=args.local_files_only,
    )
    print(_format_markdown_table(rows))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
