"""Generate SVG logo and verified A100 benchmark chart for timestral-ops."""

from __future__ import annotations

import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"

FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

BG_CANVAS = "#FAF9F5"
BG_CARD = "#FFFFFF"
BORDER = "#E4E2DA"
INK = "#18181B"
SLATE = "#52525B"
MUTED = "#71717A"
ORANGE = "#FA500F"
ORANGE_LIGHT = "#FF8205"
BLUE = "#0082E6"
BLUE_SOFT = "#7CC4FA"
GRAY_BAR = "#A1A1AA"
ORANGE_BG = "#FFF7ED"
ORANGE_BORDER = "#FED7AA"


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


def build_a100_benchmarks_svg(out_path: Path) -> None:
    """Generate timestral-ops branded assets/benchmarks_a100.svg from verified A100 results."""
    block_lens = [16, 32, 64]
    series = [
        ("Linear", [1.5728, 1.7485, 2.2175], GRAY_BAR),
        ("Timestral-5M Forward", [1.6086, 1.7132, 2.4123], BLUE_SOFT),
        ("timestral-ops (5M Bidir)", [0.8973, 1.1994, 1.6827], ORANGE),
        ("TS-ICL-v2 (39M, non comm.)", [0.7345, 1.0168, 1.6355], BLUE),
    ]

    px0, py0, pw, ph = 86.0, 172.0, 472.0, 192.0
    max_mae = 2.8

    svg = [
        f'<svg width="1200" height="456" viewBox="0 0 1200 456" fill="none" xmlns="http://www.w3.org/2000/svg" font-family="{FONT_SANS}">',
        f'  <rect width="1200" height="456" rx="18" fill="{BG_CANVAS}" stroke="{BORDER}" stroke-width="1.5"/>',
        f'  <text x="40" y="46" font-size="25" font-weight="750" fill="{INK}">timestral-ops v0.2: Verified A100 GPU Benchmarks</text>',
        f'  <text x="40" y="70" font-size="13.5" fill="{SLATE}">NVIDIA A100 40GB on identical public splits: Full ETT (4 datasets), UCR_18 (18 datasets), and UEA (8 multivariate datasets).</text>',
        "",
        "  <!-- LEFT PANEL: Full ETT Imputation MAE -->",
        f'  <rect x="36" y="88" width="548" height="344" rx="14" fill="{BG_CARD}" stroke="{BORDER}" stroke-width="1.5"/>',
        f'  <text x="58" y="114" font-size="15.5" font-weight="700" fill="{INK}">Full ETT Imputation MAE (lower is better)</text>',
        f'  <rect x="58" y="128" width="11" height="11" rx="2.5" fill="{GRAY_BAR}"/>',
        f'  <text x="74" y="138" font-size="11.2" fill="{SLATE}">Linear</text>',
        f'  <rect x="148" y="128" width="11" height="11" rx="2.5" fill="{BLUE_SOFT}"/>',
        f'  <text x="164" y="138" font-size="11.2" fill="{SLATE}">Timestral-5M Forward</text>',
        f'  <rect x="58" y="147" width="11" height="11" rx="2.5" fill="{ORANGE}"/>',
        f'  <text x="74" y="157" font-size="11.2" font-weight="700" fill="{ORANGE}">timestral-ops (5M Bidir, zero shot)</text>',
        f'  <rect x="332" y="147" width="11" height="11" rx="2.5" fill="{BLUE}"/>',
        f'  <text x="348" y="157" font-size="11.2" fill="{SLATE}">TS-ICL-v2 (39M, non commercial)</text>',
    ]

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

    svg.append(f'  <text x="{px0+pw/2:.1f}" y="416" text-anchor="middle" font-size="10.8" fill="{MUTED}">At 64 steps, timestral-ops (5M) matches TS-ICL-v2 RMSE (2.29 vs 2.30)</text>')

    # RIGHT PANEL: UCR_18 Speed vs Accuracy (log X axis)
    sx0, sy0, sw, sh = 668.0, 148.0, 466.0, 218.0
    log_min = math.log10(15.0)
    log_max = math.log10(1800.0)
    acc_min, acc_max = 89.5, 97.0

    def smx(sec: float) -> float:
        return sx0 + (math.log10(sec) - log_min) / (log_max - log_min) * sw

    def smy(acc_pct: float) -> float:
        return sy0 + sh - (acc_pct - acc_min) / (acc_max - acc_min) * sh

    svg.extend([
        "",
        "  <!-- RIGHT PANEL: UCR_18 Speed vs Accuracy -->",
        f'  <rect x="612" y="88" width="552" height="344" rx="14" fill="{BG_CARD}" stroke="{BORDER}" stroke-width="1.5"/>',
        f'  <text x="634" y="114" font-size="15.5" font-weight="700" fill="{INK}">UCR_18 Classification: Runtime vs Mean Accuracy</text>',
        f'  <text x="634" y="132" font-size="11.2" fill="{MUTED}">Top left is best (faster and more accurate). Apache 2.0 vs non commercial TS-ICL-v2.</text>',
    ])

    for acc_tick in (90, 92, 94, 96):
        ty = smy(float(acc_tick))
        svg.append(f'  <line x1="{sx0:.1f}" y1="{ty:.1f}" x2="{sx0+sw:.1f}" y2="{ty:.1f}" stroke="{BORDER}" stroke-width="1"/>')
        svg.append(f'  <text x="{sx0-10:.1f}" y="{ty+4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{acc_tick}%</text>')

    for sec_tick, label in ((20, "20s"), (60, "60s"), (200, "200s"), (600, "600s"), (1200, "1200s")):
        tx = smx(float(sec_tick))
        svg.append(f'  <line x1="{tx:.1f}" y1="{sy0:.1f}" x2="{tx:.1f}" y2="{sy0+sh:.1f}" stroke="{BORDER}" stroke-width="1" stroke-dasharray="3 3"/>')
        svg.append(f'  <text x="{tx:.1f}" y="{sy0+sh+20:.1f}" text-anchor="middle" font-size="11" fill="{MUTED}">{label}</text>')

    xv1, yv1 = smx(22.37), smy(90.96)
    xv2, yv2 = smx(73.81), smy(95.45)
    xmr, ymr = smx(58.95), smy(95.15)
    xts, yts = smx(1149.89), smy(95.51)

    svg.append(f'  <line x1="{xv1:.1f}" y1="{yv1:.1f}" x2="{xv2:.1f}" y2="{yv2:.1f}" stroke="{ORANGE}" stroke-opacity="0.55" stroke-width="2" stroke-dasharray="4 3"/>')
    mid_x = (xv2 + xts) / 2.0
    mid_y = smy(93.2)
    svg.append(f'  <line x1="{xv2:.1f}" y1="{yv2:.1f}" x2="{xts:.1f}" y2="{yts:.1f}" stroke="{ORANGE}" stroke-opacity="0.28" stroke-width="1.5" stroke-dasharray="5 4"/>')
    svg.append(f'  <rect x="{mid_x-80:.1f}" y="{mid_y-11:.1f}" width="160" height="22" rx="11" fill="{ORANGE_BG}" stroke="{ORANGE_BORDER}"/>')
    svg.append(f'  <text x="{mid_x:.1f}" y="{mid_y+4:.1f}" text-anchor="middle" font-size="10.8" font-weight="700" fill="{ORANGE}">15.6x faster, Apache 2.0</text>')

    svg.append(f'  <circle cx="{xv1:.1f}" cy="{yv1:.1f}" r="6.5" fill="{ORANGE_LIGHT}" fill-opacity="0.65" stroke="#FFFFFF" stroke-width="2"/>')
    svg.append(f'  <text x="{xv1+12:.1f}" y="{yv1+4:.1f}" font-size="11" font-weight="600" fill="{MUTED}">v0.1 (5M): 91.0% | 22.4s</text>')

    points = [
        (xv2, yv2, ORANGE, "timestral-ops v0.2 (5M pure)", "95.5% | 73.8s (+4.5 pts)", -12, -20, "start"),
        (xmr, ymr, SLATE, "MiniROCKET", "95.2% | 59.0s", -14, 10, "end"),
        (xts, yts, BLUE, "TS-ICL-v2 (39M)", "95.5% | 1150s (non comm.)", 2, 26, "end"),
    ]
    for px, py, col, title, sub, dx, dy, anchor in points:
        svg.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="{col}" stroke="#FFFFFF" stroke-width="2.5"/>')
        svg.append(f'  <text x="{px+dx:.1f}" y="{py+dy:.1f}" text-anchor="{anchor}" font-size="11.5" font-weight="700" fill="{col if col != SLATE else INK}">{title}</text>')
        svg.append(f'  <text x="{px+dx:.1f}" y="{py+dy+13:.1f}" text-anchor="{anchor}" font-size="10.2" fill="{MUTED}">{sub}</text>')

    svg.append(f'  <text x="{sx0+sw/2:.1f}" y="416" text-anchor="middle" font-size="10.8" fill="{MUTED}">UEA 8 multivariate: timestral-ops 5M hybrid 96.1% (#1) vs MiniROCKET 95.5%</text>')
    svg.append("</svg>")
    out_path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    logo_path = ASSETS_DIR / "timestral_ops_logo.svg"
    bench_path = ASSETS_DIR / "benchmarks_a100.svg"
    build_logo_svg(logo_path)
    build_a100_benchmarks_svg(bench_path)
    print(f"Generated {logo_path} ({logo_path.stat().st_size} bytes)")
    print(f"Generated {bench_path} ({bench_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
