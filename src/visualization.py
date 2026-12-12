"""Output helpers for experiment figures."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def save_figure(figure: "Figure", path: Path) -> None:
    """Save a figure using the format implied by its file extension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")


def signed_luma(clean, perturbed, k):
    """Signed RGB luma change in units of the pixel budget, before display rounding."""
    if k <= 0:
        raise ValueError("A positive budget is required for the heatmap")
    return ((perturbed - clean) @ [0.299, 0.587, 0.114]) * (255 / k)


def case_figure(sample_id, runs):
    """Render two model-specific crops, FGSM inputs and margins at native pixel size."""
    from io import BytesIO

    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    ink, muted = "#132e46", "#48637a"
    correct, changed = "#00776b", "#b84321"
    # Each image axis is exactly 224 x 224 output pixels. No resampling of noise.
    width, height = 1620, 820
    fig = Figure(figsize=(width / 100, height / 100), dpi=100, facecolor="#f6f8fb")

    def axes(x, y, w, h):
        return fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])

    def text(x, y, value, size=12, color=ink, weight="normal", align="left"):
        fig.text(x / width, 1 - y / height, value, fontsize=size, color=color,
                 va="center", ha=align, fontweight=weight)

    label = runs[0][0][0]
    text(32, 36, f"FGSM   /   {label['pred_name'].title()}   ·   {label['label']}", 20, ink, "bold")
    text(32, 74, f"{sample_id}    |    ImageNet-1K    |    CPU replay    |    ε = k / 255", 13, muted)
    text(882, 34, "Signed luma change   ΔY / ε", 13, ink, "bold")
    text(882, 70, "Blue darkens  ·  Red brightens", 12, muted)
    scale = axes(1220, 30, 360, 15)
    scale.imshow(np.linspace(-1, 1, 256)[None], cmap="RdBu_r", aspect="auto", extent=(-1, 1, 0, 1))
    scale.set_axis_off()
    for x, tick in [(1220, "−1"), (1400, "0"), (1580, "+1")]:
        text(x, 69, tick, 12, muted, align="center")

    columns = ("Clean", "FGSM   k = 4", "ΔY / ε   k = 4", "FGSM   k = 32", "ΔY / ε   k = 32")
    for col, name in enumerate(columns):
        text(144 + 240 * col, 120, name, 13, ink, "bold", "center")
    text(1420, 120, "True-class margin", 13, ink, "bold", "center")

    margins = [point["margin"] for run in runs for point, _ in run.values()]
    low, high = min(0, min(margins)), max(0, max(margins))
    pad = max(0.5, (high - low) * 0.12)
    for row, (name, run) in enumerate(zip(("ResNet-50", "ViT-Base/16"), runs, strict=True)):
        top = 151 + 311 * row
        clean = run[0][1]
        for col, k in enumerate((0, 4, 4, 32, 32)):
            left = 32 + col * 240
            ax = axes(left, top, 224, 224)
            point, pixels = run[k]
            if col in (2, 4):
                heat = signed_luma(clean, pixels, k)
                ax.imshow(heat, interpolation="none", cmap="RdBu_r", vmin=-1, vmax=1)
                text(left + 112, top + 249, f"255 × L∞ = {255 * point['linf']:.1f}", 12, muted,
                     align="center")
            else:
                ax.imshow(np.rint(pixels * 255).astype("uint8"), interpolation="none")
                caption = f"{point['pred_name']}  ·  {point['pred']}" if k else name
                color = (changed if point["success"] else correct) if k else ink
                text(left + 112, top + 249, caption, 12, color, "bold", "center")
            ax.set_axis_off()

        chart = axes(1270, top + 5, 311, 215)
        levels = list(run)
        values = [run[k][0]["margin"] for k in levels]
        colors = [changed if run[k][0]["success"] else correct for k in levels]
        positions = range(len(levels))
        chart.set_ylim(low - pad, high + pad)
        chart.yaxis.set_major_locator(MaxNLocator(5))
        chart.grid(axis="y", color="#dee6ee", linewidth=0.8)
        chart.axhline(0, color=muted, linestyle="--", linewidth=1.2)
        chart.plot(positions, values, color=ink, lw=1.8)
        chart.scatter(positions, values, c=colors, s=72, edgecolors="white", zorder=3)
        ticks = [f"{k}*" if run[k][0]["pred"] != run[k][0]["stage3_pred"] else str(k)
                 for k in levels]
        chart.set_xticks(positions, ticks)
        chart.tick_params(length=0, pad=7, labelsize=11, colors=muted)
        chart.spines[:].set_visible(False)
        text(1425, top + 271, f"k = 32      margin  {values[-1]:+.2f}", 12, colors[-1], "bold", "center")

    text(32, 787, "Top-1", 12, ink, "bold")
    text(115, 787, "Correct", 12, correct, "bold")
    text(223, 787, "Changed", 12, changed, "bold")
    text(390, 787, "Margin = true logit − strongest other logit   |   Dashed line = tie   |   Horizontal axis = k", 12, muted)
    if any(p["pred"] != p["stage3_pred"] for run in runs for p, _ in run.values()):
        text(1590, 787, "* Top-1 differs from Stage 3", 12, ink, "bold", "right")
    buffer = BytesIO()
    fig.savefig(buffer, format="png")
    return buffer.getvalue()
