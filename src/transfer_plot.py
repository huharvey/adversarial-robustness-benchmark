"""Figures for the paired Stage 5 transfer report."""


def transfer_figure(matrices, details):
    """Compare paired transfer, white-box rates and crop controls."""
    from io import BytesIO

    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    navy, muted = "#142e48", "#46617a"
    teal, red = "#00796e", "#ba4824"
    fig = Figure(figsize=(15, 10.2), dpi=124, facecolor="#f6f8fb")
    main = [r for r in matrices if r["protocol"] == "source_crop"]
    selected = next(r for r in main if r["epsilon_255"] == 8)
    n = selected["n"]
    levels = [r["epsilon_255"] for r in main]
    x = np.arange(len(levels))
    fig.text(.055, .939, "FGSM   /   Cross-model transfer", fontsize=23, color=navy, weight="bold")
    fig.text(.055, .897, f"ImageNet-1K    |    {n} shared clean-correct images    |    "
             "Pixel budget  ε = k / 255    |    R = ResNet-50    ·    V = ViT-Base/16",
             fontsize=13, color=muted)

    def panel(bounds, title):
        ax = fig.add_axes(bounds)
        ax.set_title(title, loc="left", color=navy, fontsize=14, weight="bold", pad=17)
        ax.spines[:].set_visible(False)
        ax.tick_params(labelsize=11, colors=muted, length=0, pad=7)
        return ax

    matrix = panel([.11, .545, .308, .275], "A    Source crop   /   k = 8")
    cells = [[selected[f"{src}_to_{dst}"] for dst in ("cnn", "transformer")]
             for src in ("cnn", "transformer")]
    matrix.imshow(cells, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    matrix.set_xticks([0, 1], ["Score on R", "Score on V"])
    matrix.set_yticks([0, 1], ["From R", "From V"])
    for i, values in enumerate(cells):
        for j, v in enumerate(values):
            color = "white" if v > .55 else navy
            matrix.text(j, i - .09, f"{v:.1%}", ha="center", va="center", fontsize=19,
                        weight="bold", color=color)
            matrix.text(j, i + .17, f"{round(n*v)} / {n}", ha="center", va="center",
                        color=color, fontsize=12)

    rates = panel([.548, .545, .398, .275], "B    White-box and transfer success")
    conditional = panel([.09, .118, .355, .285], "C    Transfer given source success")
    gap = panel([.548, .118, .398, .285], "D    Direction gap   /   V → R minus R → V")
    for ax in (rates, conditional, gap):
        ax.set_xticks(x, levels)
        ax.set_xlabel("Budget level k", fontsize=11, color=muted)
        ax.grid(axis="y", color="#e0e7ef")
        ax.set_axisbelow(True)
    for src, dst, label, color, marker in (
        ("cnn", "transformer", "R → V", teal, "o"),
        ("transformer", "cnn", "V → R", red, "s"),
    ):
        rates.plot(x, [r[f"{src}_to_{dst}"] for r in main], label=label,
                   color=color, marker=marker, lw=2.3)
        rates.plot(x, [r[f"{src}_to_{src}"] for r in main], color=color,
                   label=label[0] + " white-box", ls="--", lw=1.7)
        series = [r["conditional_asr"] for r in details
                  if r["protocol"] == "source_crop" and r["source"] == src]
        conditional.plot(x, series, color=color, lw=2.3, marker=marker, label=label)
    for ax in (rates, conditional):
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylim(-.025, 1.04)
        ax.legend(loc="upper left", ncols=2, fontsize=10, framealpha=.95, edgecolor="none")
    for offset, protocol, name, color in (
        (-.23, "source_crop", "Source", navy),
        (0, "fixed_cnn", "Fixed R", "#6292bb"),
        (.23, "fixed_transformer", "Fixed V", "#dfa84c"),
    ):
        values = [r["reverse_minus_forward_pp"] for r in matrices if r["protocol"] == protocol]
        gap.bar(x + offset, values, width=.22, label=name, color=color)
    gap.axhline(0, color=muted, lw=1)
    gap.set_ylabel("Percentage points", color=muted, fontsize=11)
    gap.margins(y=.24)
    gap.legend(loc="upper left", ncols=3, fontsize=10, framealpha=.95, edgecolor="none")
    fig.text(.055, .023, "A–C use each source model’s crop.   C is undefined when the source "
             "has no errors.   D also holds the crop fixed for both directions.",
             fontsize=11, color=muted)
    buffer = BytesIO()
    fig.savefig(buffer, format="png")
    return buffer.getvalue()
