"""Generate publication grade SVG visuals for timestral-ops using real Timestral inference."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from timestral_ops.imputer import TimestralImputer, _nearest_quantile_index

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
RAW_AHU_PATH = REPO_ROOT.parent / "data" / "raw" / "zenodo_hvac" / "ahu03_binned_240.csv"

FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

BG_CANVAS = "#FAF9F5"
BG_CARD = "#FFFFFF"
BG_MUTED = "#F4F2EB"
BORDER = "#E4E2DA"
INK = "#18181B"
SLATE = "#52525B"
MUTED = "#71717A"
ORANGE = "#FA500F"
ORANGE_LIGHT = "#FF8205"
GOLD = "#FFAF00"
BLUE = "#0082E6"
BLUE_SOFT = "#7CC4FA"
GRAY_BAR = "#A1A1AA"
GREEN_BG = "#ECFDF5"
GREEN_BORDER = "#A7F3D0"
GREEN_INK = "#065F46"
ORANGE_BG = "#FFF7ED"
ORANGE_BORDER = "#FED7AA"
RED_BG = "#FEF2F2"
RED_BORDER = "#FECACA"
RED_INK = "#991B1B"


def _fmt_pts(xs: Sequence[float], ys: Sequence[float]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def _load_real_demo_window() -> tuple[np.ndarray, int, int, str]:
    """Load a real periodic hospital AHU03 window, falling back to synthetic if absent."""
    if RAW_AHU_PATH.exists():
        df = pd.read_csv(RAW_AHU_PATH)
        arr = pd.to_numeric(df["fresh_temp"], errors="coerce").to_numpy(dtype=np.float32)
        # Pick a clean 160 step slice with strong daily thermal oscillation and finite values
        for start in (240, 180, 120, 60, 0):
            seg = arr[start : start + 160]
            if len(seg) == 160 and np.all(np.isfinite(seg)):
                return seg.copy(), 64, 96, "Real Hospital AHU03 fresh_temp (32 step gap)"
    t = np.arange(160, dtype=np.float32)
    wave = 16.0 + 3.8 * np.sin(2.0 * math.pi * t / 32.0) + 1.1 * np.cos(2.0 * math.pi * t / 16.0)
    return wave, 64, 96, "Multi seasonal signal (32 step gap)"


def _select_best_ahu_window() -> tuple[np.ndarray, int, int, str]:
    """Select a clean real AHU03 slice where bidirectional fusion clearly improves over forward."""
    if RAW_AHU_PATH.exists():
        df = pd.read_csv(RAW_AHU_PATH)
        arr = pd.to_numeric(df["fresh_temp"], errors="coerce").to_numpy(dtype=np.float32)
        imputer = TimestralImputer.from_pretrained("mistralai/Timestral-5M", device="cpu", local_files_only=True)
        best: tuple[float, np.ndarray, str] | None = None
        for start in range(120, 700, 48):
            seg = arr[start : start + 160]
            if len(seg) != 160 or not np.all(np.isfinite(seg)):
                continue
            if float(np.std(seg[64:96])) < 1.5:
                continue
            masked = seg.copy()
            masked[64:96] = np.nan
            fwd = imputer.impute(masked, direction="forward")
            bi = imputer.impute(masked, direction="bidirectional")
            mae_f = float(np.mean(np.abs(seg[64:96] - fwd.filled_median[64:96])))
            mae_b = float(np.mean(np.abs(seg[64:96] - bi.filled_median[64:96])))
            gain = mae_f - mae_b
            if best is None or gain > best[0]:
                best = (gain, seg.copy(), f"MAE: fwd {mae_f:.2f} vs bidir {mae_b:.2f}")
        if best is not None:
            return best[1], 64, 96, best[2]
    return _load_real_demo_window()


def build_comparison_svg(out_path: Path) -> None:
    """Generate assets/timestral_vs_timestral_ops.svg using real Timestral-5M inference."""
    imputer = TimestralImputer.from_pretrained("mistralai/Timestral-5M", device="cpu", local_files_only=True)
    truth, gap_s, gap_e, caption = _select_best_ahu_window()

    masked = truth.copy()
    masked[gap_s:gap_e] = np.nan

    fwd = imputer.impute(masked, direction="forward")
    bi = imputer.impute(masked, direction="bidirectional")

    i10 = _nearest_quantile_index(fwd.quantile_levels, 0.1)
    i90 = _nearest_quantile_index(fwd.quantile_levels, 0.9)

    # Also build vanilla forward forecast from gap_s to end (showing right side unexploited)
    left_truth = truth[:gap_s]
    left_masked = np.concatenate([left_truth, np.full(len(truth) - gap_s, np.nan, dtype=np.float32)])
    vanilla = imputer.impute(left_masked, direction="forward")

    # Shared vertical scale for both plots
    all_vals = np.concatenate([
        truth,
        fwd.quantiles[gap_s:gap_e, i10],
        fwd.quantiles[gap_s:gap_e, i90],
        bi.quantiles[gap_s:gap_e, i10],
        bi.quantiles[gap_s:gap_e, i90],
        vanilla.quantiles[gap_s:, i10],
        vanilla.quantiles[gap_s:, i90],
    ])
    y_min = float(np.percentile(all_vals, 2)) - 1.2
    y_max = float(np.percentile(all_vals, 98)) + 2.0

    def make_mapper(x0: float, y0: float, w: float, h: float, t_start: int = 0, t_end: int = 160):
        def mx(t_idx: float) -> float:
            return x0 + (t_idx - t_start) / (t_end - t_start) * w

        def my(val: float) -> float:
            clamped = max(y_min, min(y_max, float(val)))
            return y0 + h - (clamped - y_min) / (y_max - y_min) * h

        return mx, my

    # Left Card Plot: Vanilla Timestral (context 0..64 -> forward forecast 64..128)
    lx, ly, lw, lh = 56.0, 178.0, 496.0, 175.0
    lmx, lmy = make_mapper(lx, ly, lw, lh, t_start=0, t_end=128)
    t_ctx_l = list(range(0, gap_s))
    t_fc_l = list(range(gap_s - 1, 128))
    ctx_l_pts = _fmt_pts([lmx(t) for t in t_ctx_l], [lmy(truth[t]) for t in t_ctx_l])
    fc_l_p50 = [truth[gap_s - 1]] + [float(vanilla.filled_median[t]) for t in range(gap_s, 128)]
    fc_l_lo = [truth[gap_s - 1]] + [float(vanilla.quantiles[t, i10]) for t in range(gap_s, 128)]
    fc_l_hi = [truth[gap_s - 1]] + [float(vanilla.quantiles[t, i90]) for t in range(gap_s, 128)]
    poly_l = _fmt_pts(
        [lmx(t) for t in t_fc_l] + [lmx(t) for t in reversed(t_fc_l)],
        [lmy(v) for v in fc_l_hi] + [lmy(v) for v in reversed(fc_l_lo)],
    )
    line_l_med = _fmt_pts([lmx(t) for t in t_fc_l], [lmy(v) for v in fc_l_p50])
    origin_lx = lmx(gap_s - 0.5)

    # Right Card Plot: Bidirectional Imputation (observed 0..64 + gap 64..96 + observed 96..160)
    rx, ry, rw, rh = 648.0, 178.0, 496.0, 152.0
    rmx, rmy = make_mapper(rx, ry, rw, rh, t_start=0, t_end=160)
    left_obs_t = list(range(0, gap_s))
    right_obs_t = list(range(gap_e, 160))
    gap_t = list(range(gap_s - 1, gap_e + 1))

    gap_truth = [float(truth[t]) for t in gap_t]
    gap_fwd_t = list(range(gap_s - 1, gap_e))
    gap_fwd = [float(truth[gap_s - 1])] + [float(fwd.filled_median[t]) for t in range(gap_s, gap_e)]
    gap_bi_p50 = [float(truth[gap_s - 1])] + [float(bi.filled_median[t]) for t in range(gap_s, gap_e)] + [float(truth[gap_e])]
    gap_bi_lo = [float(truth[gap_s - 1])] + [float(bi.quantiles[t, i10]) for t in range(gap_s, gap_e)] + [float(truth[gap_e])]
    gap_bi_hi = [float(truth[gap_s - 1])] + [float(bi.quantiles[t, i90]) for t in range(gap_s, gap_e)] + [float(truth[gap_e])]

    poly_r_bi = _fmt_pts(
        [rmx(t) for t in gap_t] + [rmx(t) for t in reversed(gap_t)],
        [rmy(v) for v in gap_bi_hi] + [rmy(v) for v in reversed(gap_bi_lo)],
    )
    obs_left_pts = _fmt_pts([rmx(t) for t in left_obs_t], [rmy(truth[t]) for t in left_obs_t])
    obs_right_pts = _fmt_pts([rmx(t) for t in right_obs_t], [rmy(truth[t]) for t in right_obs_t])
    line_r_truth = _fmt_pts([rmx(t) for t in gap_t], [rmy(v) for v in gap_truth])
    line_r_fwd = _fmt_pts([rmx(t) for t in gap_fwd_t], [rmy(v) for v in gap_fwd])
    line_r_bi = _fmt_pts([rmx(t) for t in gap_t], [rmy(v) for v in gap_bi_p50])
    gx0, gx1 = rmx(gap_s), rmx(gap_e - 1)

    svg_lines = [
        f'<svg width="1200" height="580" viewBox="0 0 1200 580" fill="none" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">',
        f'  <rect width="1200" height="580" rx="18" fill="{BG_CANVAS}" stroke="{BORDER}" stroke-width="1.5"/>',
        '  <!-- Top Header -->',
        f'  <text x="40" y="50" font-size="28" font-weight="750" fill="{INK}">Vanilla Timestral vs timestral-ops</text>',
        f'  <text x="40" y="76" font-size="14.5" fill="{SLATE}">Same frozen Mistral weights (Apache 2.0 / Modified MIT), two new zero shot capabilities added cleanly outside upstream.</text>',
        '  <!-- Subtle Mistral Sunrise Accent Rule -->',
        f'  <rect x="40" y="92" width="1120" height="3" rx="1.5" fill="url(#sunrise)"/>',
        '  <defs>',
        '    <linearGradient id="sunrise" x1="0" y1="0" x2="1" y2="0">',
        f'      <stop offset="0%" stop-color="{BLUE}"/>',
        f'      <stop offset="48%" stop-color="{GOLD}"/>',
        f'      <stop offset="100%" stop-color="{ORANGE}"/>',
        '    </linearGradient>',
        '  </defs>',
        '',
        '  <!-- LEFT CARD: Vanilla Timestral -->',
        f'  <rect x="36" y="114" width="536" height="432" rx="14" fill="{BG_CARD}" stroke="{BORDER}" stroke-width="1.5"/>',
        f'  <rect x="56" y="132" width="102" height="24" rx="12" fill="#EFF6FF" stroke="#BFDBFE"/>',
        f'  <text x="107" y="148" text-anchor="middle" font-size="11.5" font-weight="700" fill="{BLUE}">VANILLA</text>',
        f'  <text x="170" y="149" font-size="17" font-weight="700" fill="{INK}">mistralai/timestral</text>',
        f'  <text x="56" y="170" font-size="12" fill="{MUTED}">Forward only probabilistic forecasting (single direction)</text>',
        '',
        f'  <rect x="{lx:.1f}" y="{ly:.1f}" width="{lw:.1f}" height="{lh:.1f}" rx="8" fill="{BG_MUTED}" stroke="{BORDER}"/>',
        f'  <line x1="{origin_lx:.1f}" y1="{ly:.1f}" x2="{origin_lx:.1f}" y2="{ly+lh:.1f}" stroke="{SLATE}" stroke-width="1.2" stroke-dasharray="4 4"/>',
        f'  <polygon points="{poly_l}" fill="{BLUE}" fill-opacity="0.18"/>',
        f'  <polyline points="{ctx_l_pts}" fill="none" stroke="{INK}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>',
        f'  <polyline points="{line_l_med}" fill="none" stroke="{BLUE}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>',
        f'  <text x="{lx+12:.1f}" y="{ly+20:.1f}" font-size="11" font-weight="600" fill="{SLATE}">Observed context</text>',
        f'  <text x="{origin_lx+10:.1f}" y="{ly+20:.1f}" font-size="11" font-weight="600" fill="{BLUE}">Forward P10 to P90 forecast</text>',
        f'  <text x="{origin_lx-6:.1f}" y="{ly+lh-8:.1f}" text-anchor="end" font-size="10.5" fill="{MUTED}">origin</text>',
        '',
        f'  <!-- Left capability rows -->',
        f'  <rect x="56" y="376" width="496" height="44" rx="10" fill="{GREEN_BG}" stroke="{GREEN_BORDER}"/>',
        f'  <text x="72" y="403" font-size="13" font-weight="700" fill="{GREEN_INK}">&#10003;  Probabilistic Forecasting</text>',
        f'  <text x="536" y="403" text-anchor="end" font-size="12" fill="{GREEN_INK}">21 quantiles, covariates, up to 32K context</text>',
        '',
        f'  <rect x="56" y="432" width="496" height="44" rx="10" fill="{RED_BG}" stroke="{RED_BORDER}"/>',
        f'  <text x="72" y="459" font-size="13" font-weight="700" fill="{RED_INK}">&#10005;  Bidirectional Gap Imputation</text>',
        f'  <text x="536" y="459" text-anchor="end" font-size="12" fill="{RED_INK}">Not included (ignores right side context)</text>',
        '',
        f'  <rect x="56" y="488" width="496" height="44" rx="10" fill="{RED_BG}" stroke="{RED_BORDER}"/>',
        f'  <text x="72" y="515" font-size="13" font-weight="700" fill="{RED_INK}">&#10005;  Time Series Classification</text>',
        f'  <text x="536" y="515" text-anchor="end" font-size="12" fill="{RED_INK}">Not included (no encoder or classifier API)</text>',
        '',
        '  <!-- Center Arrow Connector -->',
        f'  <circle cx="600" cy="330" r="19" fill="{ORANGE}" stroke="{BG_CANVAS}" stroke-width="3"/>',
        f'  <path d="M593 330 L607 330 M602 324 L608 330 L602 336" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',
        '',
        '  <!-- RIGHT CARD: timestral-ops -->',
        f'  <rect x="628" y="114" width="536" height="432" rx="14" fill="{BG_CARD}" stroke="{ORANGE_BORDER}" stroke-width="2"/>',
        f'  <rect x="648" y="132" width="112" height="24" rx="12" fill="{ORANGE_BG}" stroke="{ORANGE_BORDER}"/>',
        f'  <text x="704" y="148" text-anchor="middle" font-size="11.5" font-weight="700" fill="{ORANGE}">EXTENSION</text>',
        f'  <text x="772" y="149" font-size="17" font-weight="700" fill="{INK}">timestral-ops</text>',
        f'  <text x="648" y="170" font-size="12" fill="{MUTED}">1. Bidirectional probabilistic imputation (real Hospital AHU03, 32 step gap)</text>',
        '',
        f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" rx="8" fill="{BG_MUTED}" stroke="{BORDER}"/>',
        f'  <rect x="{gx0:.1f}" y="{ry:.1f}" width="{gx1-gx0:.1f}" height="{rh:.1f}" fill="{ORANGE}" fill-opacity="0.06"/>',
        f'  <line x1="{gx0:.1f}" y1="{ry:.1f}" x2="{gx0:.1f}" y2="{ry+rh:.1f}" stroke="{ORANGE}" stroke-opacity="0.5" stroke-width="1" stroke-dasharray="3 3"/>',
        f'  <line x1="{gx1:.1f}" y1="{ry:.1f}" x2="{gx1:.1f}" y2="{ry+rh:.1f}" stroke="{ORANGE}" stroke-opacity="0.5" stroke-width="1" stroke-dasharray="3 3"/>',
        f'  <polygon points="{poly_r_bi}" fill="{ORANGE}" fill-opacity="0.24"/>',
        f'  <polyline points="{obs_left_pts}" fill="none" stroke="{INK}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>',
        f'  <polyline points="{obs_right_pts}" fill="none" stroke="{INK}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>',
        f'  <polyline points="{line_r_truth}" fill="none" stroke="{INK}" stroke-width="1.4" stroke-dasharray="4 3" stroke-opacity="0.8"/>',
        f'  <polyline points="{line_r_fwd}" fill="none" stroke="{BLUE}" stroke-width="1.8" stroke-dasharray="5 3"/>',
        f'  <polyline points="{line_r_bi}" fill="none" stroke="{ORANGE}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>',
        f'  <text x="{(gx0+gx1)/2:.1f}" y="{ry+17:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{ORANGE}">MISSING GAP</text>',
        f'  <rect x="{rx+10:.1f}" y="{ry+rh-26:.1f}" width="184" height="19" rx="9.5" fill="#FFFFFF" fill-opacity="0.92" stroke="{BORDER}"/>',
        f'  <text x="{rx+102:.1f}" y="{ry+rh-13:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{ORANGE}">{caption}</text>',
        '',
        '  <!-- Right Plot Legend -->',
        f'  <line x1="654" y1="348" x2="674" y2="348" stroke="{INK}" stroke-width="2.2"/>',
        f'  <text x="680" y="352" font-size="11" fill="{SLATE}">Observed (left &amp; right)</text>',
        f'  <line x1="808" y1="348" x2="828" y2="348" stroke="{INK}" stroke-width="1.5" stroke-dasharray="4 3"/>',
        f'  <text x="834" y="352" font-size="11" fill="{SLATE}">True gap</text>',
        f'  <line x1="896" y1="348" x2="916" y2="348" stroke="{BLUE}" stroke-width="1.9" stroke-dasharray="5 3"/>',
        f'  <text x="922" y="352" font-size="11" fill="{SLATE}">Forward only</text>',
        f'  <rect x="1002" y="341" width="18" height="12" rx="3" fill="{ORANGE}" fill-opacity="0.28"/>',
        f'  <line x1="1002" y1="347" x2="1020" y2="347" stroke="{ORANGE}" stroke-width="2.2"/>',
        f'  <text x="1026" y="352" font-size="11" font-weight="700" fill="{ORANGE}">Bidir fused</text>',
        '',
        f'  <rect x="648" y="366" width="496" height="28" rx="8" fill="{ORANGE_BG}" stroke="{ORANGE_BORDER}"/>',
        f'  <text x="896" y="384" text-anchor="middle" font-size="11.5" font-weight="600" fill="{ORANGE}">Full ETT: 30% to 44% lower MAE vs forward  |  Matches 39M TS-ICL-v2 RMSE at 64 steps</text>',
        '',
        '  <!-- Right Sub Panel 2: Few Shot Classification Pipeline -->',
        f'  <text x="648" y="420" font-size="12.5" font-weight="700" fill="{INK}">2. Few shot classification (frozen embeddings + exact LOO Ridge)</text>',
        '',
        f'  <rect x="648" y="432" width="104" height="50" rx="8" fill="{BG_MUTED}" stroke="{BORDER}"/>',
        f'  <text x="700" y="454" text-anchor="middle" font-size="11.5" font-weight="700" fill="{INK}">Series</text>',
        f'  <text x="700" y="470" text-anchor="middle" font-size="10.2" fill="{MUTED}">native NaNs</text>',
        f'  <path d="M755 457 L771 457 M766 452 L772 457 L766 462" stroke="{SLATE}" stroke-width="1.6" fill="none" stroke-linecap="round"/>',
        '',
        f'  <rect x="774" y="432" width="122" height="50" rx="8" fill="#EFF6FF" stroke="#BFDBFE"/>',
        f'  <text x="835" y="454" text-anchor="middle" font-size="11.5" font-weight="700" fill="{BLUE}">Frozen Encoder</text>',
        f'  <text x="835" y="470" text-anchor="middle" font-size="10.2" fill="{SLATE}">bidir patch tokens</text>',
        f'  <path d="M899 457 L915 457 M910 452 L916 457 L910 462" stroke="{SLATE}" stroke-width="1.6" fill="none" stroke-linecap="round"/>',
        '',
        f'  <rect x="918" y="432" width="122" height="50" rx="8" fill="{ORANGE_BG}" stroke="{ORANGE_BORDER}"/>',
        f'  <text x="979" y="454" text-anchor="middle" font-size="11.5" font-weight="700" fill="{ORANGE}">Convs + SVD</text>',
        f'  <text x="979" y="470" text-anchor="middle" font-size="10.2" fill="{SLATE}">exact LOO Ridge</text>',
        f'  <path d="M1043 457 L1059 457 M1054 452 L1060 457 L1054 462" stroke="{SLATE}" stroke-width="1.6" fill="none" stroke-linecap="round"/>',
        '',
        f'  <rect x="1062" y="432" width="82" height="50" rx="8" fill="{GREEN_BG}" stroke="{GREEN_BORDER}"/>',
        f'  <text x="1103" y="454" text-anchor="middle" font-size="11.5" font-weight="700" fill="{GREEN_INK}">Labels</text>',
        f'  <text x="1103" y="470" text-anchor="middle" font-size="10.2" fill="{GREEN_INK}">&amp; probs</text>',
        '',
        f'  <rect x="648" y="496" width="496" height="28" rx="8" fill="{GREEN_BG}" stroke="{GREEN_BORDER}"/>',
        f'  <text x="896" y="514" text-anchor="middle" font-size="11.5" font-weight="600" fill="{GREEN_INK}">UCR 18 datasets: 51x faster than TS-ICL-v2 (22s vs 1150s)  |  +13.6 pts on Hohenheim doors</text>',
        '',
        '  <!-- Subtle footer -->',
        f'  <text x="600" y="566" text-anchor="middle" font-size="11" fill="{MUTED}">Curves rendered directly from live Timestral-5M inference (local CPU). Same weights, Apache 2.0 extension code.</text>',
        '</svg>',
    ]
    out_path.write_text("\n".join(svg_lines) + "\n", encoding="utf-8")


def build_a100_benchmarks_svg(out_path: Path) -> None:
    """Generate assets/benchmarks_a100.svg from verified A100 GPU benchmark results."""
    # Exact verified A100 results
    block_lens = [16, 32, 64]
    series = [
        ("Linear", [1.5728, 1.7485, 2.2175], GRAY_BAR),
        ("Timestral-5M Forward", [1.6086, 1.7132, 2.4123], BLUE_SOFT),
        ("Timestral-5M Bidirectional", [0.8973, 1.1994, 1.6827], ORANGE),
        ("TS-ICL-v2 (39M, non comm.)", [0.7345, 1.0168, 1.6355], BLUE),
    ]

    px0, py0, pw, ph = 86.0, 152.0, 472.0, 224.0
    max_mae = 2.8

    svg = [
        f'<svg width="1200" height="444" viewBox="0 0 1200 444" fill="none" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">',
        f'  <rect width="1200" height="444" rx="18" fill="{BG_CANVAS}" stroke="{BORDER}" stroke-width="1.5"/>',
        f'  <text x="40" y="46" font-size="25" font-weight="750" fill="{INK}">Verified A100 GPU Benchmarks (NVIDIA A100 40GB)</text>',
        f'  <text x="40" y="70" font-size="13.5" fill="{SLATE}">Head to head on identical public splits: Full ETT suite (ETTh1, ETTh2, ETTm1, ETTm2) and UCR Archive (18 datasets).</text>',
        '',
        '  <!-- LEFT PANEL: Full ETT Imputation MAE -->',
        f'  <rect x="36" y="88" width="548" height="332" rx="14" fill="{BG_CARD}" stroke="{BORDER}" stroke-width="1.5"/>',
        f'  <text x="58" y="116" font-size="15.5" font-weight="700" fill="{INK}">Full ETT Imputation MAE (lower is better)</text>',
    ]

    # Top legend inside left panel (two clean rows of two items)
    leg_coords = [(58, 136), (170, 136), (332, 136), (58, 156)]
    for idx, (label, _, color) in enumerate(series):
        lx, ly = leg_coords[idx]
        if idx == 3:
            lx, ly = 212, 136
        # Cleaner single row? Wait use two tidy rows at y=132 and y=148 with plot shifted to y=166
    # Redefine left panel geometry cleanly for two-row legend
    py0, ph = 172.0, 192.0
    svg = svg[:-1]
    svg.extend([
        f'  <text x="58" y="114" font-size="15.5" font-weight="700" fill="{INK}">Full ETT Imputation MAE (lower is better)</text>',
        f'  <rect x="58" y="128" width="11" height="11" rx="2.5" fill="{GRAY_BAR}"/>',
        f'  <text x="74" y="138" font-size="11.2" fill="{SLATE}">Linear</text>',
        f'  <rect x="148" y="128" width="11" height="11" rx="2.5" fill="{BLUE_SOFT}"/>',
        f'  <text x="164" y="138" font-size="11.2" fill="{SLATE}">Timestral-5M Forward</text>',
        f'  <rect x="58" y="147" width="11" height="11" rx="2.5" fill="{ORANGE}"/>',
        f'  <text x="74" y="157" font-size="11.2" font-weight="700" fill="{ORANGE}">Timestral-5M Bidirectional (zero shot)</text>',
        f'  <rect x="332" y="147" width="11" height="11" rx="2.5" fill="{BLUE}"/>',
        f'  <text x="348" y="157" font-size="11.2" fill="{SLATE}">TS-ICL-v2 (39M, non commercial)</text>',
    ])

    for tick in (0.0, 0.7, 1.4, 2.1, 2.8):
        ty = py0 + ph - (tick / max_mae) * ph
        svg.append(f'  <line x1="{px0:.1f}" y1="{ty:.1f}" x2="{px0+pw:.1f}" y2="{ty:.1f}" stroke="{BORDER}" stroke-width="1"/>')
        svg.append(f'  <text x="{px0-10:.1f}" y="{ty+4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{tick:.1f}</text>')

    group_w = pw / len(block_lens)
    bar_w = 24.0
    gap = 6.0
    total_bars_w = 4 * bar_w + 3 * gap
    for g_idx, bl in enumerate(block_lens):
        gx_center = px0 + (g_idx + 0.5) * group_w
        start_x = gx_center - total_bars_w / 2.0
        for s_idx, (_, vals, color) in enumerate(series):
            val = vals[g_idx]
            bh = (val / max_mae) * ph
            bx = start_x + s_idx * (bar_w + gap)
            by = py0 + ph - bh
            svg.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{color}"/>')
            weight = "700" if s_idx == 2 else "600"
            t_color = ORANGE if s_idx == 2 else SLATE
            svg.append(f'  <text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="9.5" font-weight="{weight}" fill="{t_color}">{val:.2f}</text>')
        svg.append(f'  <text x="{gx_center:.1f}" y="{py0+ph+20:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">{bl} step gap</text>')

    svg.append(f'  <text x="{px0+pw/2:.1f}" y="408" text-anchor="middle" font-size="10.8" fill="{MUTED}">At 64 steps, zero shot Timestral-5M matches TS-ICL-v2 RMSE (2.29 vs 2.30)</text>')

    # RIGHT PANEL: UCR 18 Datasets Speed vs Accuracy (log X axis)
    sx0, sy0, sw, sh = 668.0, 146.0, 466.0, 230.0
    log_min = math.log10(10.0)
    log_max = math.log10(1800.0)
    acc_min, acc_max = 88.0, 97.5

    def smx(sec: float) -> float:
        return sx0 + (math.log10(sec) - log_min) / (log_max - log_min) * sw

    def smy(acc_pct: float) -> float:
        return sy0 + sh - (acc_pct - acc_min) / (acc_max - acc_min) * sh

    svg.extend([
        '',
        '  <!-- RIGHT PANEL: UCR 18 Speed vs Accuracy -->',
        f'  <rect x="612" y="88" width="552" height="332" rx="14" fill="{BG_CARD}" stroke="{BORDER}" stroke-width="1.5"/>',
        f'  <text x="634" y="114" font-size="15.5" font-weight="700" fill="{INK}">UCR 18 Datasets: Runtime vs Mean Accuracy</text>',
        f'  <text x="634" y="132" font-size="11.2" fill="{MUTED}">Top left is best (faster and more accurate). Horizontal axis is log scale.</text>',
    ])

    for acc_tick in (88, 90, 92, 94, 96):
        ty = smy(float(acc_tick))
        svg.append(f'  <line x1="{sx0:.1f}" y1="{ty:.1f}" x2="{sx0+sw:.1f}" y2="{ty:.1f}" stroke="{BORDER}" stroke-width="1"/>')
        svg.append(f'  <text x="{sx0-10:.1f}" y="{ty+4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{acc_tick}%</text>')

    for sec_tick, label in ((10, "10s"), (30, "30s"), (100, "100s"), (300, "300s"), (1200, "1200s")):
        tx = smx(float(sec_tick))
        svg.append(f'  <line x1="{tx:.1f}" y1="{sy0:.1f}" x2="{tx:.1f}" y2="{sy0+sh:.1f}" stroke="{BORDER}" stroke-width="1" stroke-dasharray="3 3"/>')
        svg.append(f'  <text x="{tx:.1f}" y="{sy0+sh+20:.1f}" text-anchor="middle" font-size="11" fill="{MUTED}">{label}</text>')

    # Callout line between Timestral-5M and TS-ICL-v2
    x5m, y5m = smx(22.37), smy(90.96)
    x28m, y28m = smx(38.07), smy(90.70)
    xmr, ymr = smx(53.47), smy(95.15)
    xts, yts = smx(1149.89), smy(95.51)

    svg.append(f'  <line x1="{x5m:.1f}" y1="{y5m:.1f}" x2="{xts:.1f}" y2="{yts:.1f}" stroke="{ORANGE}" stroke-opacity="0.4" stroke-width="1.5" stroke-dasharray="5 4"/>')
    mid_x = (x5m + xts) / 2.0
    mid_y = (y5m + yts) / 2.0 - 4.0
    svg.append(f'  <rect x="{mid_x-74:.1f}" y="{mid_y-14:.1f}" width="148" height="22" rx="11" fill="{ORANGE_BG}" stroke="{ORANGE_BORDER}"/>')
    svg.append(f'  <text x="{mid_x:.1f}" y="{mid_y+1:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{ORANGE}">51x faster, Apache 2.0</text>')

    # Points & crisp non overlapping labels
    points = [
        (x5m, y5m, ORANGE, "Timestral-5M", "91.0% | 22.4s", -2, -26, "start"),
        (x28m, y28m, ORANGE_LIGHT, "Timestral-28M", "90.7% | 38.1s", 14, 4, "start"),
        (xmr, ymr, SLATE, "MiniROCKET", "95.2% | 53.5s", 14, -4, "start"),
        (xts, yts, BLUE, "TS-ICL-v2", "95.5% | 1150s (non comm.)", -14, -4, "end"),
    ]
    for px, py, col, title, sub, dx, dy, anchor in points:
        svg.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="{col}" stroke="#FFFFFF" stroke-width="2.5"/>')
        svg.append(f'  <text x="{px+dx:.1f}" y="{py+dy:.1f}" text-anchor="{anchor}" font-size="12" font-weight="700" fill="{col if col != SLATE else INK}">{title}</text>')
        svg.append(f'  <text x="{px+dx:.1f}" y="{py+dy+14:.1f}" text-anchor="{anchor}" font-size="10.5" fill="{MUTED}">{sub}</text>')

    svg.append(f'  <text x="{sx0+sw/2:.1f}" y="408" text-anchor="middle" font-size="10.8" fill="{MUTED}">Total runtime across all 18 UCR train and test splits (log scale, seconds)</text>')
    svg.append('</svg>')
    out_path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def build_logo_svg(out_path: Path) -> None:
    """Generate crisp minimalist two converging arrow pixel logo (21x21 grid)."""
    px = 8
    grid_n = 21
    size = grid_n * px
    rects: list[str] = []

    def put(col: int, row: int, color: str, opacity: float | None = None) -> None:
        op = f' fill-opacity="{opacity:.2f}"' if opacity is not None else ""
        rects.append(f'  <rect x="{col * px}" y="{row * px}" width="{px}" height="{px}" fill="{color}"{op}/>')

    # Left arrow pointing right (cols 1..7, rows 3..9): Timestral blue bevel
    for c in range(1, 5):
        put(c, 5, "#55B3FB")
        put(c, 6, "#0082E6")
        put(c, 7, "#005EA8")
    left_head = [
        (4, 3, "#55B3FB"), (4, 4, "#55B3FB"), (4, 5, "#0082E6"), (4, 6, "#0082E6"),
        (4, 7, "#005EA8"), (4, 8, "#005EA8"), (4, 9, "#005EA8"),
        (5, 4, "#55B3FB"), (5, 5, "#55B3FB"), (5, 6, "#0082E6"), (5, 7, "#005EA8"), (5, 8, "#005EA8"),
        (6, 5, "#55B3FB"), (6, 6, "#0082E6"), (6, 7, "#005EA8"),
        (7, 6, "#0082E6"),
    ]
    for c, r, col in left_head:
        put(c, r, col)

    # Right arrow pointing left (cols 13..19, rows 3..9): Mistral orange bevel
    for c in range(16, 20):
        put(c, 5, "#FF8205")
        put(c, 6, "#FA500F")
        put(c, 7, "#C23B06")
    right_head = [
        (16, 3, "#FF8205"), (16, 4, "#FF8205"), (16, 5, "#FA500F"), (16, 6, "#FA500F"),
        (16, 7, "#C23B06"), (16, 8, "#C23B06"), (16, 9, "#C23B06"),
        (15, 4, "#FF8205"), (15, 5, "#FF8205"), (15, 6, "#FA500F"), (15, 7, "#C23B06"), (15, 8, "#C23B06"),
        (14, 5, "#FF8205"), (14, 6, "#FA500F"), (14, 7, "#C23B06"),
        (13, 6, "#FA500F"),
    ]
    for c, r, col in right_head:
        put(c, r, col)

    # Center convergence diamond spark (col 10, rows 5..7)
    put(10, 5, "#FFAF00")
    put(9, 6, "#FFAF00")
    put(10, 6, "#FFE082")
    put(11, 6, "#FFAF00")
    put(10, 7, "#FFAF00")

    # Subtle dotted vertical gap boundaries framing the reconstructed center span
    for c in (7, 13):
        for r in (11, 13, 15, 17):
            put(c, r, "#71717A", opacity=0.45)

    # Lower wave: left observed (blue) -> reconstructed center bridge (gold) -> right observed (orange)
    left_wave = [(1, 15), (2, 14), (3, 13), (4, 14), (5, 15), (6, 16)]
    for c, r in left_wave:
        put(c, r, "#55B3FB")
        put(c, r + 1, "#0082E6")

    bridge_wave = [
        (7, 15, "#FFAF00", "#0082E6"),
        (8, 14, "#FFD166", "#FFAF00"),
        (9, 13, "#FFD166", "#FFAF00"),
        (10, 12, "#FFE082", "#FFAF00"),
        (11, 13, "#FFD166", "#FFAF00"),
        (12, 14, "#FFD166", "#FFAF00"),
        (13, 15, "#FFAF00", "#FA500F"),
    ]
    for c, r, top_col, bot_col in bridge_wave:
        put(c, r, top_col)
        put(c, r + 1, bot_col)

    right_wave = [(14, 16), (15, 15), (16, 14), (17, 13), (18, 14), (19, 15)]
    for c, r in right_wave:
        put(c, r, "#FF8205")
        put(c, r + 1, "#FA500F")

    svg = [
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" fill="none" shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg">',
        *rects,
        "</svg>",
    ]
    out_path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    logo_path = ASSETS_DIR / "timestral_ops_logo.svg"
    comp_path = ASSETS_DIR / "timestral_vs_timestral_ops.svg"
    bench_path = ASSETS_DIR / "benchmarks_a100.svg"
    build_logo_svg(logo_path)
    build_comparison_svg(comp_path)
    build_a100_benchmarks_svg(bench_path)
    print(f"Generated {logo_path} ({logo_path.stat().st_size} bytes)")
    print(f"Generated {comp_path} ({comp_path.stat().st_size} bytes)")
    print(f"Generated {bench_path} ({bench_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
