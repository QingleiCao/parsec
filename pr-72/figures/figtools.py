"""Helpers for publication figures. Use together with paper.mplstyle (serif,
IEEE/ACM/NeurIPS) or nature.mplstyle (sans, Nature family).

    import matplotlib.pyplot as plt, figtools as ft
    plt.style.use("paper.mplstyle")
    fig, ax = plt.subplots(figsize=ft.figsize("ieee", cols=1))
    ...
    ft.save(fig, "fig_scaling")        # fig_scaling.pdf + .png preview
"""
from __future__ import annotations
import itertools
import matplotlib.pyplot as plt

# Usable text widths in inches. Verify against the venue class file.
WIDTHS = {
    "ieee":    {1: 3.5,  2: 7.16},   # IEEEtran (SC, IPDPS, CLUSTER, TPDS)
    "acm":     {1: 3.33, 2: 7.0},    # acmart sigconf (PPoPP, ICS, HPDC)
    "neurips": {1: 5.5,  2: 5.5},    # single-column 5.5 in text width
    "icml":    {1: 3.25, 2: 6.75},
    "nature":  {1: 3.5,  2: 7.2},    # 89 mm / 183 mm
    "llncs":   {1: 4.8,  2: 4.8},
    "nsf":     {1: 6.5,  2: 6.5},    # 1-inch margins, US letter; wrapfigure: width=3.1
    "doe":     {1: 6.5,  2: 6.5},    # typical 1-inch margins; the solicitation decides
    "nih":     {1: 7.5,  2: 7.5},    # 0.5-inch minimum margins; wrapfigure: width=3.6
    "elsevier":{1: 3.5,  2: 7.2},
}

# Categorical palette, same order as the style files. Chosen by search so every
# pair stays >= 16.8 CAM02-UCS apart under simulated deuteranopia, protanopia and
# tritanopia (Okabe-Ito: 11.0). Line-safe on white: the first four. AMBER and SKY
# are light (L* ~77): use them for fills, bars and bands, not thin lines.
BLUE, CORAL, TEAL, WINE, AMBER, SKY = ("#2E5E9A", "#D9634C", "#2A9D8F",
                                       "#903241", "#E2B85A", "#8FC1DE")
PALETTE = [BLUE, CORAL, TEAL, WINE, AMBER, SKY]
# Roles: the paper's own method is BLUE everywhere; the strongest competitor CORAL;
# other baselines GRAY (or TEAL/WINE if they must be told apart); references REF.
OURS, RIVAL = BLUE, CORAL
GRAY = "#8C8C8C"         # baselines / de-emphasized series
REF = "#4D4D4D"          # ideal lines, thresholds, annotations
INK = "#262626"          # text and axes if not pure black

# Ordered ramp for precision (or any ordered category): high -> low bits.
# Evenly stepped lightness (L* 24, 38, 52, 66, 79, 91), so it reads in grayscale.
PRECISION_RAMP = ["#043875", "#075F88", "#088999", "#4AB293", "#ADCF82", "#FEE2AE"]

def precision_colors(k: int):
    """k colors spread evenly over PRECISION_RAMP (interpolated in sRGB between
    neighbours; endpoints kept). k=4 -> FP64, FP32, FP16, FP8 for example."""
    import numpy as np
    from matplotlib.colors import to_rgb, to_hex
    ramp = np.array([to_rgb(c) for c in PRECISION_RAMP])
    pos = np.linspace(0, len(ramp) - 1, k)
    out = []
    for p in pos:
        i = min(int(p), len(ramp) - 2); f = p - i
        out.append(to_hex((1 - f) * ramp[i] + f * ramp[i + 1]))
    return out

def bar_styles(n: int):
    """[(color, hatch), ...] for bars/areas, which carry no marker. The first three
    differ in lightness (L* 39, 56, 77) and read in grayscale; from the fourth on a
    hatch is added. Use with edgecolor="white" (or INK for hatched bars)."""
    base = [BLUE, CORAL, AMBER, TEAL, WINE, SKY]
    hatches = ["", "", "", "////", "....", "\\\\\\\\"]
    return [(base[i % 6], hatches[i % 6]) for i in range(n)]

def tint(color, f: float = 0.18):
    """Mix color with white (f = share of color). Schematic box fills: 0.12-0.20,
    with the stroke in the full color."""
    from matplotlib.colors import to_rgb, to_hex
    r, g, b = to_rgb(color)
    return to_hex((1 - f + f * r, 1 - f + f * g, 1 - f + f * b))

def text_on(color) -> str:
    """Black or white label text for a filled region of this color."""
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(color)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.42 else "black"
MARKERS = ["o", "s", "^", "D", "v", "x", "+"]
LINESTYLES = ["-", "--", "-.", ":", "-", "--", "-."]

def figsize(profile: str = "ieee", cols: int = 1, aspect: float = 0.62, width: float | None = None):
    """(width, height) in inches. aspect = height/width; 0.62 ~ golden ratio."""
    w = width if width is not None else WIDTHS[profile][cols]
    return (w, w * aspect)

def series_styles(n: int):
    """[(color, marker, linestyle), ...] so series differ in grayscale too."""
    return list(itertools.islice(zip(itertools.cycle(PALETTE),
                                     itertools.cycle(MARKERS),
                                     itertools.cycle(LINESTYLES)), n))

def panel_labels(axes, style: str = "nature", x: float = -0.18, y: float = 1.02):
    """Add a, b, c (nature: bold lowercase) or (a), (b) (ieee) at each panel's top-left."""
    for i, ax in enumerate(axes):
        ch = chr(ord("a") + i)
        if style == "nature":
            ax.text(x, y, ch, transform=ax.transAxes, fontweight="bold", fontsize=8, va="bottom", ha="left")
        else:
            ax.text(x, y, f"({ch})", transform=ax.transAxes, fontsize=8, va="bottom", ha="left")

def ideal_line(ax, x, y0, kind="speedup", label="ideal", **kw):
    """Ideal strong-scaling reference, thin dotted gray.
    kind="speedup": y = y0 * x/x[0];  kind="time": y = y0 * x[0]/x."""
    y = [y0 * xi / x[0] for xi in x] if kind == "speedup" else [y0 * x[0] / xi for xi in x]
    ax.plot(x, y, color="0.4", linestyle=":", linewidth=0.8, label=label, zorder=1, **kw)
    return y

def label_end(ax, x, y, text, color, dy_pt=0.0, **kw):
    """Direct-label one series at its last point. dy_pt nudges vertically (points)."""
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, dy_pt), textcoords="offset points",
                color=color, va="center", ha="left", fontsize=plt.rcParams["legend.fontsize"], **kw)

def label_ends(ax, series, min_gap_pt=None):
    """Direct-label several series at their last points, pushing labels apart
    vertically so they never overlap. series = [(x, y, text, color), ...].
    Call after axis limits/scales are final (e.g. after set_yscale)."""
    fig = ax.figure; fig.canvas.draw()
    fs = plt.rcParams["legend.fontsize"]; gap = min_gap_pt or fs * 1.15
    pts = [ax.transData.transform((x[-1], y[-1])) for x, y, *_ in series]
    order = sorted(range(len(series)), key=lambda i: pts[i][1])
    pix_per_pt = fig.dpi / 72.0
    ypos = [pts[i][1] for i in order]
    for k in range(1, len(order)):                       # push up
        ypos[k] = max(ypos[k], ypos[k-1] + gap * pix_per_pt)
    for k in range(len(order)-2, -1, -1):                # push down if needed
        ypos[k] = min(ypos[k], ypos[k+1] - gap * pix_per_pt)
    for k, i in enumerate(order):
        x, y, text, color = series[i][:4]
        dy = (ypos[k] - pts[i][1]) / pix_per_pt
        label_end(ax, x, y, text, color, dy_pt=dy)

def callout(ax, xy, text, xytext, **kw):
    """Annotate the figure's main message with a thin arrow."""
    ax.annotate(text, xy=xy, xytext=xytext, textcoords="data",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="0.2", shrinkA=0, shrinkB=2),
                fontsize=plt.rcParams["legend.fontsize"], color="0.2", **kw)

def save(fig, stem: str, png_preview: bool = True, word: bool = False):
    """PDF (+ 200-dpi PNG preview). word=True also writes .svg (vector, inserts
    into Word 365) and a 600-dpi PNG fallback, for proposals assembled in Word."""
    fig.savefig(f"{stem}.pdf")
    if png_preview:
        fig.savefig(f"{stem}.png", dpi=200)
    if word:
        fig.savefig(f"{stem}.svg")
        fig.savefig(f"{stem}_600dpi.png", dpi=600)
    return f"{stem}.pdf"
