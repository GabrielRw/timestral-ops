"""Standalone Hugging Face Gradio Space for timestral-ops."""

from __future__ import annotations

import base64
import csv
import html
import io
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from timestral_ops import (
    TimestralClassifier,
    TimestralEncoder,
    TimestralImputer,
)
from timestral_ops.classifier import LOORidgeClassifier

SPACE_DIR = Path(__file__).resolve().parent
DATA_DIR = SPACE_DIR / "data"
ASSETS_DIR = SPACE_DIR / "assets"

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_SERIES_LEN = 320
MIN_SERIES_LEN = 64

DEFAULT_MODEL = "mistralai/Timestral-5M"
AVAILABLE_MODELS = ["mistralai/Timestral-5M", "mistralai/Timestral-28M"]
LOCAL_FILES_ONLY = os.environ.get("TIMESTRAL_LOCAL_ONLY", "0") == "1"

PRESET_AHU03 = "Hospital AHU03 (Real HVAC, CC BY 4.0)"
PRESET_HOHENHEIM = "Hohenheim Cold Storage (Real Cold Room, CC BY 4.0)"
PRESET_CAVE_SYNTH = "Cheese Aging Cave (Synthetic 12 C + 5h Defrost)"
PRESET_CHOICES = [PRESET_AHU03, PRESET_HOHENHEIM, PRESET_CAVE_SYNTH]

_SKIP_COL_HINTS = ("step", "index", "idx", "id", "date", "time", "timestamp", "heure", "horodatage")


@lru_cache(maxsize=2)
def _load_shared_forecaster(model_id: str, local_files_only: bool) -> Any:
    """Load and cache one TimestralForecaster shared across imputer and encoder."""
    imputer = TimestralImputer.from_pretrained(
        model_id,
        device="cpu",
        local_files_only=local_files_only,
    )
    return imputer.forecaster


def _get_imputer(model_id: str, local_files_only: bool) -> TimestralImputer:
    forecaster = _load_shared_forecaster(model_id, local_files_only)
    return TimestralImputer(forecaster=forecaster)


def _get_encoder(model_id: str, local_files_only: bool) -> TimestralEncoder:
    forecaster = _load_shared_forecaster(model_id, local_files_only)
    return TimestralEncoder(model=forecaster.model, device="cpu")


def _decode_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return raw.decode("cp1252")
        except UnicodeDecodeError:
            return raw.decode("utf-8", errors="replace")


def _parse_locale_float(val: str) -> float:
    text = val.strip().replace("\u00a0", "").replace("\u202f", "").replace(" ", "")
    text = re.sub(r"(?i)(°c|°f|%hr|%rh|%|hr|rh)$", "", text).strip()
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    return float(text)


def parse_uploaded_csv(raw_bytes: bytes, column_name: str = "") -> tuple[np.ndarray, str]:
    """Parse uploaded CSV bytes safely into a 1D float32 array trimmed to MAX_SERIES_LEN."""
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded file exceeds the 5 MB Space limit.")

    text = _decode_bytes(raw_bytes)
    lines = [line for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    if not lines:
        raise ValueError("Uploaded CSV contains no data rows.")

    sample = "\n".join(lines[:5])
    delimiter = ";" if sample.count(";") > sample.count(",") else "\t" if sample.count("\t") > sample.count(",") else ","
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("Could not detect CSV column headers.")

    fields = [f.strip() for f in reader.fieldnames if f is not None]
    raw_rows = list(reader)
    if not raw_rows:
        raise ValueError("Uploaded CSV contains headers but zero rows.")

    target_col: str | None = None
    requested = column_name.strip()
    if requested:
        for orig in reader.fieldnames:
            if orig and orig.strip().lower() == requested.lower():
                target_col = orig
                break
        if target_col is None:
            raise ValueError(f"Column {requested!r} not found. Available columns: {fields}")
    else:
        for orig in reader.fieldnames:
            if not orig:
                continue
            low = orig.strip().lower()
            if any(h == low or low.startswith(f"{h}_") or low.startswith(f"{h} ") for h in _SKIP_COL_HINTS):
                continue
            parsed_count = 0
            for row in raw_rows[:40]:
                cell = (row.get(orig) or "").strip()
                if not cell:
                    continue
                try:
                    _parse_locale_float(cell)
                    parsed_count += 1
                except ValueError:
                    continue
            if parsed_count >= 5:
                target_col = orig
                break

    if target_col is None:
        raise ValueError(f"Could not find a numeric measurement column. Available columns: {fields}")

    values: list[float] = []
    for row in raw_rows:
        cell = (row.get(target_col) or "").strip()
        if not cell or cell.lower() in ("nan", "none", "null", "n/a"):
            values.append(float("nan"))
            continue
        try:
            values.append(_parse_locale_float(cell))
        except ValueError:
            values.append(float("nan"))

    arr = np.asarray(values, dtype=np.float32)
    finite_idx = np.where(np.isfinite(arr))[0]
    if len(finite_idx) < MIN_SERIES_LEN:
        raise ValueError(
            f"Need at least {MIN_SERIES_LEN} valid numeric points in column {target_col.strip()!r}, found {len(finite_idx)}."
        )

    if len(arr) > MAX_SERIES_LEN:
        arr = arr[-MAX_SERIES_LEN:]

    # Fill any tiny existing NaNs strictly for clean masked benchmark evaluation.
    if not np.all(np.isfinite(arr)):
        arr = pd.Series(arr).interpolate(limit_direction="both").to_numpy(dtype=np.float32)
    return arr, target_col.strip()


def load_preset_series(preset_name: str) -> tuple[np.ndarray, str, str]:
    """Load one of the built in CC BY 4.0 or synthetic presets."""
    if preset_name == PRESET_AHU03:
        df = pd.read_csv(DATA_DIR / "ahu03_sample.csv")
        arr = pd.to_numeric(df["fresh_temp"], errors="coerce").to_numpy(dtype=np.float32)
        return arr, "Fresh Air Temp (C)", "Zenodo 23401404 (CC BY 4.0)"
    if preset_name == PRESET_HOHENHEIM:
        df = pd.read_csv(DATA_DIR / "hohenheim_sample.csv")
        arr = pd.to_numeric(df["temperature_c"], errors="coerce").to_numpy(dtype=np.float32)
        return arr, "Cold Room Temp (C)", "Zenodo 15130001 (CC BY 4.0)"

    # Deterministic synthetic cheese aging cave (15 min steps, 80 hours total).
    t = np.arange(MAX_SERIES_LEN, dtype=np.float64)
    rng = np.random.default_rng(42)
    diurnal = 0.75 * np.sin(2.0 * np.pi * t / 96.0 - 0.6)
    drift = 0.25 * np.sin(2.0 * np.pi * t / 280.0)
    defrost_phase = t % 20.0
    defrost = 2.1 * np.exp(-0.5 * ((defrost_phase - 2.0) / 1.15) ** 2)
    noise = rng.normal(0.0, 0.09, size=MAX_SERIES_LEN)
    arr = (12.0 + diurnal + drift + defrost + noise).astype(np.float32)
    return arr, "Cave Temp (C)", "Synthetic 12 C aging cave with 5 h defrost cycle"


def _nearest_q_idx(levels: tuple[float, ...], target: float) -> int:
    return int(np.argmin([abs(lv - target) for lv in levels]))


def _linear_fill_gap(values: np.ndarray, start: int, end: int) -> np.ndarray:
    left_ok = start > 0 and np.isfinite(values[start - 1])
    right_ok = end < len(values) and np.isfinite(values[end])
    gap_len = end - start
    if left_ok and right_ok:
        return np.linspace(values[start - 1], values[end], gap_len + 2, dtype=np.float64)[1:-1]
    if left_ok:
        return np.full(gap_len, float(values[start - 1]), dtype=np.float64)
    if right_ok:
        return np.full(gap_len, float(values[end]), dtype=np.float64)
    return np.zeros(gap_len, dtype=np.float64)


def _svg_polyline(xs: np.ndarray, ys: np.ndarray) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def render_imputation_svg(
    truth: np.ndarray,
    gap_start: int,
    gap_end: int,
    linear_gap: np.ndarray,
    fwd_gap: np.ndarray,
    bid_gap: np.ndarray,
    bid_p10: np.ndarray,
    bid_p90: np.ndarray,
    y_label: str,
    title: str,
) -> str:
    """Render a crisp Mistral styled inline SVG comparing imputation strategies."""
    width = 920
    height = 370
    pad_l, pad_r, pad_t, pad_b = 62, 24, 54, 56
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    # Focus slightly around the masked gap while keeping generous context on both sides.
    view_pad = max(48, (gap_end - gap_start) * 2)
    v0 = max(0, gap_start - view_pad)
    v1 = min(len(truth), gap_end + view_pad)
    idx = np.arange(v0, v1)
    y_ctx = truth[v0:v1]

    all_vals = np.concatenate([y_ctx, linear_gap, fwd_gap, bid_gap, bid_p10, bid_p90])
    y_min = float(np.nanmin(all_vals))
    y_max = float(np.nanmax(all_vals))
    margin = max((y_max - y_min) * 0.12, 0.35)
    y_min -= margin
    y_max += margin

    def sx(step: np.ndarray | float) -> Any:
        return pad_l + (step - v0) / max(v1 - v0 - 1, 1) * plot_w

    def sy(val: np.ndarray | float) -> Any:
        return pad_t + (y_max - val) / max(y_max - y_min, 1e-6) * plot_h

    gap_x0 = float(sx(gap_start))
    gap_x1 = float(sx(gap_end - 1))
    gap_steps = np.arange(gap_start, gap_end)
    gx = sx(gap_steps)

    # P10 to P90 shaded polygon.
    upper_pts = [(float(x), float(y)) for x, y in zip(gx, sy(bid_p90))]
    lower_pts = [(float(x), float(y)) for x, y in zip(gx[::-1], sy(bid_p10[::-1]))]
    band_d = " ".join(f"{x:.1f},{y:.1f}" for x, y in upper_pts + lower_pts)

    grid_lines: list[str] = []
    for tick in np.linspace(y_min, y_max, 5):
        ty = float(sy(tick))
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{width - pad_r}" y2="{ty:.1f}" stroke="#E5E1D8" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{ty + 4:.1f}" text-anchor="end" fill="#52525B" font-size="11">{tick:.1f}</text>'
        )

    x_ticks: list[str] = []
    for step_t in np.linspace(v0, v1 - 1, 6):
        tx = float(sx(step_t))
        x_ticks.append(
            f'<text x="{tx:.1f}" y="{height - 30}" text-anchor="middle" fill="#52525B" font-size="11">{int(round(step_t))}</text>'
        )

    # Observed left and right context curves.
    left_poly = _svg_polyline(sx(np.arange(v0, gap_start + 1)), sy(truth[v0 : gap_start + 1])) if gap_start > v0 else ""
    right_poly = _svg_polyline(sx(np.arange(gap_end - 1, v1)), sy(truth[gap_end - 1 : v1])) if gap_end < v1 else ""

    safe_title = html.escape(title)
    safe_ylabel = html.escape(y_label)

    return f"""
<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg"
     style="background:#FFFDF7;border:1px solid #E5E1D8;border-radius:10px;font-family:Inter,system-ui,sans-serif;">
  <rect x="0" y="0" width="920" height="5" fill="#FF7000"/>
  <text x="{pad_l}" y="30" fill="#111113" font-size="15" font-weight="700">{safe_title}</text>
  <text x="{width - pad_r}" y="30" text-anchor="end" fill="#71717A" font-size="11">{safe_ylabel} | masked gap [{gap_start}, {gap_end})</text>
  {"".join(grid_lines)}
  <rect x="{gap_x0:.1f}" y="{pad_t}" width="{max(gap_x1 - gap_x0, 2.0):.1f}" height="{plot_h}" fill="#FEE2E2" fill-opacity="0.55"/>
  <line x1="{gap_x0:.1f}" y1="{pad_t}" x2="{gap_x0:.1f}" y2="{pad_t + plot_h}" stroke="#DC2626" stroke-width="1" stroke-dasharray="4 3"/>
  <line x1="{gap_x1:.1f}" y1="{pad_t}" x2="{gap_x1:.1f}" y2="{pad_t + plot_h}" stroke="#DC2626" stroke-width="1" stroke-dasharray="4 3"/>
  <text x="{(gap_x0 + gap_x1) * 0.5:.1f}" y="{pad_t + 14}" text-anchor="middle" fill="#991B1B" font-size="10" font-weight="600">OUTAGE GAP</text>

  <polygon points="{band_d}" fill="#FF7000" fill-opacity="0.18"/>
  <polyline points="{left_poly}" fill="none" stroke="#18181B" stroke-width="2.0"/>
  <polyline points="{right_poly}" fill="none" stroke="#18181B" stroke-width="2.0"/>
  <polyline points="{_svg_polyline(gx, sy(truth[gap_start:gap_end]))}" fill="none" stroke="#18181B" stroke-width="1.8" stroke-dasharray="5 4"/>
  <polyline points="{_svg_polyline(gx, sy(linear_gap))}" fill="none" stroke="#71717A" stroke-width="1.8" stroke-dasharray="2 3"/>
  <polyline points="{_svg_polyline(gx, sy(fwd_gap))}" fill="none" stroke="#2563EB" stroke-width="2.0"/>
  <polyline points="{_svg_polyline(gx, sy(bid_gap))}" fill="none" stroke="#FF7000" stroke-width="2.8"/>

  {"".join(x_ticks)}
  <g transform="translate({pad_l}, {height - 12})" font-size="11" fill="#27272A">
    <line x1="0" y1="-4" x2="18" y2="-4" stroke="#18181B" stroke-width="2"/><text x="23" y="0">Observed / Truth</text>
    <line x1="145" y1="-4" x2="163" y2="-4" stroke="#71717A" stroke-width="2" stroke-dasharray="2 3"/><text x="168" y="0">Linear</text>
    <line x1="230" y1="-4" x2="248" y2="-4" stroke="#2563EB" stroke-width="2"/><text x="253" y="0">Forward Only</text>
    <line x1="355" y1="-4" x2="373" y2="-4" stroke="#FF7000" stroke-width="3"/><text x="378" y="0" font-weight="700">Bidirectional (timestral-ops)</text>
    <rect x="572" y="-10" width="14" height="10" fill="#FF7000" fill-opacity="0.22" stroke="#FF7000" stroke-opacity="0.5"/><text x="592" y="0">P10 to P90 band</text>
  </g>
</svg>
""".strip()


def render_classification_svg(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    door_probs: np.ndarray,
    title: str,
) -> str:
    """Render a crisp 2x2 confusion matrix and test probability strip as inline SVG."""
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    order = np.argsort(door_probs)
    sorted_probs = door_probs[order]
    sorted_true = y_true[order]

    width = 920
    height = 310
    bars_x = 405
    bars_w = 480
    bars_y = 70
    bars_h = 190
    bar_step = bars_w / max(len(sorted_probs), 1)

    bars_svg: list[str] = []
    for i, (p, yt) in enumerate(zip(sorted_probs, sorted_true)):
        bh = max(float(p) * bars_h, 2.0)
        bx = bars_x + i * bar_step
        by = bars_y + bars_h - bh
        color = "#FF7000" if int(yt) == 1 else "#3F3F46"
        bars_svg.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(bar_step - 2.0, 2.0):.1f}" height="{bh:.1f}" fill="{color}" rx="1.5"/>'
        )

    thresh_y = bars_y + bars_h * 0.5
    safe_title = html.escape(title)

    return f"""
<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg"
     style="background:#FFFDF7;border:1px solid #E5E1D8;border-radius:10px;font-family:Inter,system-ui,sans-serif;">
  <rect x="0" y="0" width="920" height="5" fill="#FF7000"/>
  <text x="28" y="32" fill="#111113" font-size="15" font-weight="700">{safe_title}</text>

  <text x="195" y="64" text-anchor="middle" fill="#52525B" font-size="12" font-weight="600">Confusion Matrix (Unseen Days)</text>
  <text x="155" y="88" text-anchor="middle" fill="#52525B" font-size="11">Pred Closed</text>
  <text x="255" y="88" text-anchor="middle" fill="#52525B" font-size="11">Pred Door</text>
  <text x="98" y="142" text-anchor="end" fill="#52525B" font-size="11">True Closed</text>
  <text x="98" y="222" text-anchor="end" fill="#52525B" font-size="11">True Door</text>

  <rect x="108" y="98" width="94" height="74" rx="6" fill="#DCFCE7" stroke="#86EFAC"/>
  <text x="155" y="142" text-anchor="middle" fill="#166534" font-size="24" font-weight="700">{tn}</text>
  <rect x="208" y="98" width="94" height="74" rx="6" fill="#FEE2E2" stroke="#FCA5A5"/>
  <text x="255" y="142" text-anchor="middle" fill="#991B1B" font-size="24" font-weight="700">{fp}</text>
  <rect x="108" y="178" width="94" height="74" rx="6" fill="#FEE2E2" stroke="#FCA5A5"/>
  <text x="155" y="222" text-anchor="middle" fill="#991B1B" font-size="24" font-weight="700">{fn}</text>
  <rect x="208" y="178" width="94" height="74" rx="6" fill="#FFEDD5" stroke="#FDBA74"/>
  <text x="255" y="222" text-anchor="middle" fill="#9A3412" font-size="24" font-weight="700">{tp}</text>

  <text x="{bars_x + bars_w * 0.5:.1f}" y="64" text-anchor="middle" fill="#52525B" font-size="12" font-weight="600">Predicted Door Probability Across {len(sorted_probs)} Test Windows</text>
  <rect x="{bars_x}" y="{bars_y}" width="{bars_w}" height="{bars_h}" fill="#FAF6EE" stroke="#E5E1D8"/>
  {"".join(bars_svg)}
  <line x1="{bars_x}" y1="{thresh_y:.1f}" x2="{bars_x + bars_w}" y2="{thresh_y:.1f}" stroke="#DC2626" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="{bars_x + bars_w - 4}" y="{thresh_y - 5:.1f}" text-anchor="end" fill="#991B1B" font-size="10">0.50 threshold</text>

  <g transform="translate({bars_x}, {height - 20})" font-size="11" fill="#27272A">
    <rect x="0" y="-10" width="12" height="10" fill="#3F3F46" rx="1.5"/><text x="17" y="0">True Closed Window</text>
    <rect x="165" y="-10" width="12" height="10" fill="#FF7000" rx="1.5"/><text x="182" y="0">True Door Opened Window</text>
  </g>
</svg>
""".strip()


def run_imputation_demo(
    preset_name: str,
    uploaded_file: Any,
    column_name: str,
    model_id: str,
    gap_len: int,
    gap_start_pct: int,
    *,
    local_files_only: bool | None = None,
) -> tuple[str, str]:
    """Run Linear vs Forward Timestral vs Bidirectional timestral-ops on one masked gap."""
    use_local = LOCAL_FILES_ONLY if local_files_only is None else local_files_only

    if uploaded_file is not None:
        file_path = uploaded_file if isinstance(uploaded_file, (str, Path)) else getattr(uploaded_file, "name", uploaded_file)
        if isinstance(file_path, (bytes, bytearray)):
            raw_bytes = bytes(file_path)
            source_note = "Uploaded CSV"
        else:
            raw_bytes = Path(file_path).read_bytes()
            source_note = f"Uploaded `{Path(file_path).name}`"
        series, y_label = parse_uploaded_csv(raw_bytes, column_name=column_name or "")
    else:
        series, y_label, source_note = load_preset_series(preset_name)

    n = len(series)
    gap_len_i = int(max(8, min(int(gap_len), min(64, n // 3))))
    pct = max(0.20, min(float(gap_start_pct) / 100.0, 0.75))
    gap_start = int(round((n - gap_len_i) * pct))
    gap_start = max(16, min(gap_start, n - gap_len_i - 16))
    gap_end = gap_start + gap_len_i

    masked = series.copy()
    masked[gap_start:gap_end] = np.nan
    truth = series[gap_start:gap_end].astype(np.float64)

    t0 = time.perf_counter()
    lin_gap = _linear_fill_gap(masked, gap_start, gap_end)
    lin_ms = (time.perf_counter() - t0) * 1000.0

    imputer = _get_imputer(model_id, local_files_only=use_local)

    t0 = time.perf_counter()
    fwd_res = imputer.impute(masked, direction="forward")
    fwd_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    bid_res = imputer.impute(masked, direction="bidirectional")
    bid_ms = (time.perf_counter() - t0) * 1000.0

    idx10 = _nearest_q_idx(bid_res.quantile_levels, 0.1)
    idx90 = _nearest_q_idx(bid_res.quantile_levels, 0.9)

    fwd_gap = fwd_res.filled_median[gap_start:gap_end].astype(np.float64)
    fwd_p10 = fwd_res.quantiles[gap_start:gap_end, idx10].astype(np.float64)
    fwd_p90 = fwd_res.quantiles[gap_start:gap_end, idx90].astype(np.float64)

    bid_gap = bid_res.filled_median[gap_start:gap_end].astype(np.float64)
    bid_p10 = bid_res.quantiles[gap_start:gap_end, idx10].astype(np.float64)
    bid_p90 = bid_res.quantiles[gap_start:gap_end, idx90].astype(np.float64)

    def _metrics(pred: np.ndarray, p10: np.ndarray | None, p90: np.ndarray | None) -> tuple[float, float, str, str]:
        mae = float(np.mean(np.abs(pred - truth)))
        rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
        if p10 is not None and p90 is not None:
            cov = float(np.mean((truth >= p10) & (truth <= p90))) * 100.0
            width = float(np.mean(p90 - p10))
            return mae, rmse, f"{cov:.1f}%", f"{width:.3f}"
        return mae, rmse, "N/A", "N/A"

    lin_mae, lin_rmse, lin_cov, lin_wid = _metrics(lin_gap, None, None)
    fwd_mae, fwd_rmse, fwd_cov, fwd_wid = _metrics(fwd_gap, fwd_p10, fwd_p90)
    bid_mae, bid_rmse, bid_cov, bid_wid = _metrics(bid_gap, bid_p10, bid_p90)

    gain_vs_lin = ((lin_mae - bid_mae) / max(lin_mae, 1e-6)) * 100.0
    svg = render_imputation_svg(
        truth=series,
        gap_start=gap_start,
        gap_end=gap_end,
        linear_gap=lin_gap,
        fwd_gap=fwd_gap,
        bid_gap=bid_gap,
        bid_p10=bid_p10,
        bid_p90=bid_p90,
        y_label=y_label,
        title=f"{model_id} Outage Gap Reconstruction ({gap_len_i} steps)",
    )

    md = (
        f"Source: {source_note} | Window length: `{n}` steps | Gap: `[{gap_start}, {gap_end})`\n\n"
        "| Method | MAE | RMSE | 80% Coverage | 80% Width | CPU Latency |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
        f"| Linear Interpolation | {lin_mae:.3f} | {lin_rmse:.3f} | {lin_cov} | {lin_wid} | {lin_ms:.1f} ms |\n"
        f"| Forward Only (`Timestral`) | {fwd_mae:.3f} | {fwd_rmse:.3f} | {fwd_cov} | {fwd_wid} | {fwd_ms:.1f} ms |\n"
        f"| **Bidirectional (`timestral-ops`)** | **{bid_mae:.3f}** | **{bid_rmse:.3f}** | **{bid_cov}** | **{bid_wid}** | **{bid_ms:.1f} ms** |\n\n"
        f"Error change vs linear interpolation: **`{gain_vs_lin:+.1f}%` MAE reduction** (positive means bidirectional improved). "
        "Observed points outside the masked gap remain bit identical."
    )
    return svg, md


def _raw_summary_features(x: np.ndarray) -> np.ndarray:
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


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    classes = np.unique(y_true)
    recalls = [float(np.mean(y_pred[y_true == c] == c)) for c in classes if np.any(y_true == c)]
    return float(np.mean(recalls)) if recalls else 0.0


def _subsample_stratified(x: np.ndarray, y: np.ndarray, train_pct: int) -> tuple[np.ndarray, np.ndarray]:
    pct = max(20, min(int(train_pct), 100))
    if pct >= 100:
        return x, y
    keep: list[int] = []
    for cls in np.unique(y):
        idxs = np.where(y == cls)[0]
        k = max(4, int(round(len(idxs) * (pct / 100.0))))
        pick = np.linspace(0, len(idxs) - 1, num=min(k, len(idxs)), dtype=int)
        keep.extend(idxs[pick].tolist())
    keep_arr = np.asarray(sorted(keep), dtype=int)
    return x[keep_arr], y[keep_arr]


def run_classification_demo(
    model_id: str,
    feature_preset: str,
    train_pct: int,
    *,
    local_files_only: bool | None = None,
) -> tuple[str, str]:
    """Run v0.2 dual causal classification on the Hohenheim door opening split."""
    use_local = LOCAL_FILES_ONLY if local_files_only is None else local_files_only
    npz = np.load(DATA_DIR / "hohenheim_doors_split.npz", allow_pickle=True)
    x_train_full = npz["x_train"].astype(np.float32)
    y_train_full = npz["y_train"].astype(np.int64)
    x_test = npz["x_test"].astype(np.float32)
    y_test = npz["y_test"].astype(np.int64)

    x_train, y_train = _subsample_stratified(x_train_full, y_train_full, train_pct)
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))

    # Fast summary statistics baseline.
    t0 = time.perf_counter()
    base_clf = LOORidgeClassifier()
    base_clf.fit(_raw_summary_features(x_train), y_train)
    base_pred = base_clf.predict(_raw_summary_features(x_test))
    base_ms = (time.perf_counter() - t0) * 1000.0
    base_acc = float(np.mean(base_pred == y_test))
    base_bal = _balanced_accuracy(y_test, base_pred)

    # timestral-ops v0.2 dual causal classifier reusing cached model weights.
    encoder = _get_encoder(model_id, local_files_only=use_local)
    clf = TimestralClassifier(
        encoder=encoder,
        representation_mode="auto",
        encoding_mode="dual_causal",
        shifts=(0, 8, 16, 24),
        min_series_len=128,
        feature_preset=feature_preset,
        head="auto",
        global_norm=True,
    )
    t0 = time.perf_counter()
    res = clf.classify(x_train, y_train, x_test)
    clf_sec = time.perf_counter() - t0

    y_pred = np.asarray(res.predictions, dtype=np.int64)
    cls_list = [int(c) for c in res.classes]
    door_idx = cls_list.index(1) if 1 in cls_list else 0
    door_probs = np.asarray(res.probabilities[:, door_idx], dtype=np.float64)

    acc = float(np.mean(y_pred == y_test))
    bal_acc = _balanced_accuracy(y_test, y_pred)
    loo_acc = float(res.loo_scores.get(res.selected_mode, {}).get("loo_accuracy", 0.0))

    svg = render_classification_svg(
        y_true=y_test,
        y_pred=y_pred,
        door_probs=door_probs,
        title=f"{model_id} v0.2 ({feature_preset}) on Hohenheim Door Openings",
    )

    md = (
        f"Strict chronological split at `2024 09 06` (zero temporal leakage across days). "
        f"Train: `{n_pos}` door opened / `{n_neg}` closed ({int(train_pct)}% of pool). "
        f"Test: `{int(np.sum(y_test == 1))}` door opened / `{int(np.sum(y_test == 0))}` closed.\n\n"
        "| Method | Test Acc | Balanced Acc | Train LOO Acc | Mode | CPU Time |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
        f"| Raw Summary Stats + LOO Ridge | {base_acc * 100:.2f}% | {base_bal * 100:.2f}% | N/A | stats | {base_ms:.0f} ms |\n"
        f"| **`timestral-ops` v0.2 ({feature_preset})** | **{acc * 100:.2f}%** | **{bal_acc * 100:.2f}%** | **{loo_acc * 100:.2f}%** | `{res.selected_mode}` | **{clf_sec:.2f} s** |\n\n"
        "Zero gradient updates, zero fine tuning, and 6 raw multivariate sensor channels (`SENSOR01`, `SENSOR02`, `SENSOR04` temp + RH) from Zenodo `15130001` (CC BY 4.0)."
    )
    return svg, md


def _svg_data_uri(svg_path: Path) -> str:
    encoded = base64.b64encode(svg_path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def build_demo() -> Any:
    """Construct the 3 tab Gradio 5 interface."""
    import gradio as gr

    logo_uri = _svg_data_uri(ASSETS_DIR / "timestral_ops_logo.svg")
    bench_uri = _svg_data_uri(ASSETS_DIR / "benchmarks_a100.svg")

    with gr.Blocks(title="timestral-ops: Mistral Timestral Extensions") as demo:
        gr.HTML(
            f"""
            <div style="display:flex;align-items:center;gap:16px;padding:8px 0 4px 0;">
              <img src="{logo_uri}" alt="timestral-ops logo" width="60" height="60"/>
              <div>
                <h1 style="margin:0;font-size:1.75rem;line-height:1.2;">timestral-ops</h1>
                <p style="margin:4px 0 0 0;color:#52525B;font-size:0.95rem;">
                  Zero shot bidirectional outage imputation and v0.2 dual causal few shot classification for unmodified <strong>Mistral Timestral</strong> checkpoints (Apache 2.0).
                </p>
              </div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Bidirectional Outage Imputation"):
                with gr.Row():
                    preset_dd = gr.Dropdown(
                        choices=PRESET_CHOICES,
                        value=PRESET_AHU03,
                        label="Real Dataset Preset",
                    )
                    model_imp = gr.Dropdown(
                        choices=AVAILABLE_MODELS,
                        value=DEFAULT_MODEL,
                        label="Timestral Model (CPU)",
                    )
                with gr.Row():
                    gap_len_sl = gr.Slider(
                        minimum=16,
                        maximum=64,
                        step=8,
                        value=32,
                        label="Masked Gap Length (steps)",
                    )
                    gap_pos_sl = gr.Slider(
                        minimum=25,
                        maximum=70,
                        step=5,
                        value=45,
                        label="Gap Start Position (%)",
                    )
                with gr.Accordion("Or upload your own CSV (max 5 MB, last 320 rows used)", open=False):
                    with gr.Row():
                        csv_file = gr.File(label="CSV File (UTF 8 or Windows 1252, comma or semicolon)", file_types=[".csv", ".txt"])
                        csv_col = gr.Textbox(label="Numeric Column Name (optional)", placeholder="Leave empty to auto detect")

                run_imp_btn = gr.Button("Run Bidirectional Imputation", variant="primary")
                imp_svg = gr.HTML()
                imp_md = gr.Markdown()

                run_imp_btn.click(
                    fn=run_imputation_demo,
                    inputs=[preset_dd, csv_file, csv_col, model_imp, gap_len_sl, gap_pos_sl],
                    outputs=[imp_svg, imp_md],
                )

            with gr.Tab("Few Shot Event Classification (v0.2)"):
                gr.Markdown(
                    "Classify **Door Opened** versus **Steady Closed** windows on real University of Hohenheim cold storage telemetry "
                    "(`6` multivariate channels, strict chronological unseen test days after `2024 09 06`)."
                )
                with gr.Row():
                    model_clf = gr.Dropdown(
                        choices=AVAILABLE_MODELS,
                        value=DEFAULT_MODEL,
                        label="Timestral Model (CPU)",
                    )
                    preset_clf = gr.Radio(
                        choices=["pure", "hybrid"],
                        value="pure",
                        label="Feature Preset (`pure` = frozen Timestral only)",
                    )
                    train_pct_sl = gr.Radio(
                        choices=[25, 50, 100],
                        value=100,
                        label="Training Pool Used (%)",
                    )

                run_clf_btn = gr.Button("Run Few Shot Classification", variant="primary")
                clf_svg = gr.HTML()
                clf_md = gr.Markdown()

                run_clf_btn.click(
                    fn=run_classification_demo,
                    inputs=[model_clf, preset_clf, train_pct_sl],
                    outputs=[clf_svg, clf_md],
                )

            with gr.Tab("Verified A100 Benchmarks"):
                gr.HTML(
                    f'<img src="{bench_uri}" alt="Verified A100 GPU benchmarks for timestral-ops v0.2" style="width:100%;max-width:940px;border-radius:10px;border:1px solid #E5E1D8;"/>'
                )
                gr.Markdown(
                    "### Headline Results (`NVIDIA A100-SXM4-40GB` and Apple M4 CPU)\n\n"
                    "| Benchmark | `timestral-ops` v0.2 | Strongest Baseline | Note |\n"
                    "| :--- | :--- | :--- | :--- |\n"
                    "| `UCR` 20 Univariate Acc | **95.54%** (`5M` pure) | `MiniROCKET` 95.18% | **#1 overall** |\n"
                    "| `UCR_18` vs `TS-ICL-v2` | **95.45%** in **73.8 s** | `TS-ICL-v2` 95.51% in 1,149.9 s | **15.6x faster** |\n"
                    "| `UEA` 8 Multivariate Acc | **96.13%** (`5M` hybrid) | `MiniROCKET` 95.51% | **#1 overall** |\n"
                    "| Hohenheim Door Openings | **97.73%** (`28M` pure / `5M` hybrid) | Summary Stats 72.73% | Unseen future days |\n"
                    "| `ETT` 64 Step Imputation | **1.6827** MAE / **2.2939** RMSE | Linear 2.2175 / Forward 2.4123 | Matches 39M `TS-ICL-v2` RMSE |\n\n"
                    "Links: [GabrielRw/timestral-ops](https://github.com/GabrielRw/timestral-ops) | "
                    "[GabrielRw/Cheesestral](https://github.com/GabrielRw/Cheesestral) | "
                    "[Mistral Timestral collection](https://huggingface.co/collections/mistralai/timestral)"
                )

    return demo


if __name__ == "__main__":
    # Warm up default 5M checkpoint once so the first visitor sees instant results.
    _load_shared_forecaster(DEFAULT_MODEL, local_files_only=LOCAL_FILES_ONLY)
    build_demo().launch()
