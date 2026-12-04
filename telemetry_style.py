"""Light MedTech / Digital EEG Workstation styling for Matplotlib and Plotly."""

from __future__ import annotations

import matplotlib as mpl
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

# Structural surfaces and typography inks
CANVAS = "#F4F7FA"
SURFACE = "#FFFFFF"
RAIL = "#EDF2F7"
BORDER = "#D8E1EC"
SPINE = "#CBD5E1"
GRID = "#E2E8F0"
GRID_MINOR = "#F1F5F9"
TICKS = "#475569"
MUTED = "#64748B"
PRIMARY = "#0F172A"

# Restrained high-contrast clinical trace and accent inks
TRACE_NAVY = "#1E3A5F"
TRACE_TEAL = "#0D7A8A"
TRACE_BLUE = "#3B82F6"
TRACE_SLATE = "#64748B"
ACCENT = TRACE_TEAL
ACCENT_BLUE = "#0F6CBD"
NEGATIVE = "#B91C1C"
ALERT = "#C2410C"
WATCH = "#B45309"

SERIES = (TRACE_NAVY, TRACE_TEAL, TRACE_BLUE, TRACE_SLATE)
CLASS_COLORS = (TRACE_TEAL, TRACE_NAVY, ALERT)

# Sequential light clinical scale (white -> pale teal -> clinical teal -> deep navy)
INTENSITY = LinearSegmentedColormap.from_list(
    "clinical_intensity",
    ["#F8FAFC", "#E6F4F1", "#99D5CE", "#0D7A8A", "#1E3A5F"],
)

# Diverging scale centered on clean alabaster (cool navy negative <-> warm crimson positive)
DIVERGING = LinearSegmentedColormap.from_list(
    "clinical_diverging",
    ["#1E3A5F", "#64748B", "#F8FAFC", "#EA580C", "#B91C1C"],
)

# Band shading tints for continuous PSD display (very subtle clinical overlays)
BAND_SHADES = (
    ("delta", 0.5, 4.0, "rgba(100, 116, 139, 0.06)"),
    ("theta", 4.0, 8.0, "rgba(59, 130, 246, 0.06)"),
    ("alpha", 8.0, 13.0, "rgba(13, 122, 138, 0.08)"),
    ("beta", 13.0, 30.0, "rgba(30, 58, 95, 0.06)"),
    ("gamma", 30.0, 45.0, "rgba(180, 83, 9, 0.05)"),
)


def apply_plot_theme() -> None:
    """Apply clean Light MedTech EEG review styling to Matplotlib."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.edgecolor": SURFACE,
        "text.color": PRIMARY,
        "axes.labelcolor": TICKS,
        "axes.titlecolor": PRIMARY,
        "axes.edgecolor": SPINE,
        "xtick.color": TICKS,
        "ytick.color": TICKS,
        "axes.prop_cycle": cycler(color=SERIES),
        "axes.grid": True,
        "axes.grid.which": "major",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.65,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "legend.facecolor": SURFACE,
        "legend.edgecolor": BORDER,
        "legend.framealpha": 0.96,
        "legend.fancybox": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "IBM Plex Sans", "Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "semibold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })


def style_calibration_axes(ax: mpl.axes.Axes, *, minor_x: bool = True, minor_y: bool = True) -> None:
    """Apply EEG paper calibration gridlines (major #E2E8F0, minor #F1F5F9) to an axis."""
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.grid(True, which="major", color=GRID, linewidth=0.7)
    if minor_x or minor_y:
        ax.minorticks_on()
        ax.grid(True, which="minor", color=GRID_MINOR, linewidth=0.45)
        if not minor_x:
            ax.xaxis.grid(False, which="minor")
        if not minor_y:
            ax.yaxis.grid(False, which="minor")
        ax.tick_params(which="minor", length=0)


def apply_plotly_theme(fig: object, *, height: int | None = None, margin: dict[str, int] | None = None) -> object:
    """Style a Plotly Figure like modern clinical EEG / neurology review software."""
    layout_kwargs: dict[str, object] = {
        "paper_bgcolor": SURFACE,
        "plot_bgcolor": SURFACE,
        "font": {
            "family": "Inter, IBM Plex Sans, Segoe UI, system-ui, sans-serif",
            "size": 12,
            "color": PRIMARY,
        },
        "colorway": list(SERIES),
        "margin": margin or {"l": 56, "r": 20, "t": 24, "b": 42},
        "hoverlabel": {
            "bgcolor": SURFACE,
            "bordercolor": BORDER,
            "font": {
                "family": "IBM Plex Mono, JetBrains Mono, Consolas, monospace",
                "size": 11,
                "color": PRIMARY,
            },
        },
        "legend": {
            "bgcolor": "rgba(255, 255, 255, 0.92)",
            "bordercolor": BORDER,
            "borderwidth": 1,
            "font": {"size": 11, "color": TICKS},
        },
    }
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        minor={"showgrid": True, "gridcolor": GRID_MINOR, "gridwidth": 0.6},
        zeroline=False,
        linecolor=SPINE,
        linewidth=1,
        tickfont={"color": TICKS, "size": 11, "family": "IBM Plex Mono, Consolas, monospace"},
        title_font={"color": TICKS, "size": 11},
        mirror=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        minor={"showgrid": True, "gridcolor": GRID_MINOR, "gridwidth": 0.6},
        zeroline=True,
        zerolinecolor="#CBD5E1",
        zerolinewidth=1,
        linecolor=SPINE,
        linewidth=1,
        tickfont={"color": TICKS, "size": 11, "family": "IBM Plex Mono, Consolas, monospace"},
        title_font={"color": TICKS, "size": 11},
        mirror=False,
    )
    return fig
