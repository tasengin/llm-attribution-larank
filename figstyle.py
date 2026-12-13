"""Shared publication matplotlib styling and CVD-safe palette."""
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXTWIDTH_IN = 398.2 / 72.27  # 5.5099 in
MIN_SAFE_IN = 245.0 / 72.27 + 0.01  # 3.400 in

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"

SLOT1, SLOT2, SLOT3 = "#2a78d6", "#eb6834", "#1baf7a"
CATEGORICAL = (SLOT1, SLOT2, SLOT3)

MODEL_COLOR = {
    "larank": SLOT1,
    "linear_svm": SLOT2, "linear_svc": SLOT2,
    "logistic": SLOT3,
    "knn": INK2,
    "finetuned_classifier": INK2,
}
MODEL_MARKER = {
    "larank": "o", "linear_svm": "s", "linear_svc": "s",
    "logistic": "^", "knn": "D", "finetuned_classifier": "v",
}
MODEL_LABEL = {
    "larank": "LaRank", "linear_svm": "Linear SVM", "linear_svc": "Linear SVM",
    "logistic": "Logistic reg.", "knn": "$k$-NN",
    "finetuned_classifier": "Fine-tuned clf.",
}

SEQ_BLUE = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]
INK_FLIP = 0.67


def _relative_luminance(hex_color):
    h = hex_color.lstrip("#")
    ch = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255
        ch.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]


def _contrast(a, b):
    la, lb = sorted((_relative_luminance(a), _relative_luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def blue_cmap():
    return LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)


def cell_ink(value, vmax):
    """Text color for a heatmap cell, flipping to white on dark fills."""
    return "#ffffff" if vmax > 0 and value >= INK_FLIP * vmax else INK


_NIMBUS = "/usr/share/fonts/urw-base35/NimbusRoman-{}.otf"


def use_paper_style():
    """Configure serif typography and publication plot defaults."""
    family = "STIXGeneral"
    try:
        for face in ("Regular", "Bold", "Italic", "BoldItalic"):
            p = Path(_NIMBUS.format(face))
            if p.exists():
                fm.fontManager.addfont(str(p))
        if any(f.name == "Nimbus Roman" for f in fm.fontManager.ttflist):
            family = "Nimbus Roman"
    except Exception:  # noqa: BLE001
        pass

    mpl.rcParams.update({
        "font.family": family,
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "figure.titlesize": 8,
        "axes.linewidth": 0.6, "axes.edgecolor": INK,
        "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID, "grid.linewidth": 0.5,
        "lines.linewidth": 1.2, "lines.markersize": 3.5,
        "legend.frameon": False, "legend.handlelength": 1.4,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
    })
    return family


def new_fig(ncols=1, nrows=1, height=2.2, width=TEXTWIDTH_IN, **kw):
    return plt.subplots(nrows, ncols, figsize=(width, height), **kw)


def despine(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)


def panel_label(ax, letter):
    ax.text(
        -0.14, 1.04, f"({letter})", transform=ax.transAxes,
        fontsize=8, fontweight="bold", va="bottom", ha="left", color=INK,
    )


FIGDIR = Path(__file__).resolve().parent / "figures"


def save(fig, stem, outdir=None):
    """Write vector PDF and 600 dpi PNG into `outdir` (default: figures/)."""
    outdir = Path(outdir) if outdir else FIGDIR
    outdir.mkdir(parents=True, exist_ok=True)
    w = fig.get_size_inches()[0]
    assert w >= MIN_SAFE_IN, f"{stem}: width {w:.2f}in < {MIN_SAFE_IN:.2f}in"
    pdf = outdir / f"{stem}.pdf"
    fig.savefig(pdf)
    fig.savefig(outdir / f"{stem}.png", dpi=600)
    plt.close(fig)
    print(f"  wrote {pdf}")
    return pdf
