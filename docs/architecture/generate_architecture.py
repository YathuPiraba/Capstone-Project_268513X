"""Generate the UrbanFlow AI submission architecture diagram.

This documentation-only script uses Matplotlib primitives and does not load
project data, models, predictions, or checkpoints. Run it from any directory;
the SVG and PNG are written beside this source file.
"""

from __future__ import annotations

from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch


OUTPUT_DIR = Path(__file__).resolve().parent

COLORS = {
    "ink": "#172033",
    "muted": "#526079",
    "line": "#7A879D",
    "canvas": "#F7F9FC",
    "panel": "#FFFFFF",
    "data": "#DCEBFA",
    "process": "#E7F1EA",
    "model": "#F1E8F7",
    "graph": "#E6E2F5",
    "evaluate": "#FFF0D9",
    "planned": "#F1F3F6",
    "accent": "#2F6F9F",
    "graph_accent": "#6657A5",
    "planned_accent": "#7C8797",
}


def rounded_box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str = COLORS["line"],
    fontsize: float = 10.5,
    weight: str = "normal",
    dashed: bool = False,
    wrap: int = 27,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.006,rounding_size=0.014",
        linewidth=1.35,
        edgecolor=edgecolor,
        facecolor=facecolor,
        linestyle=(0, (5, 4)) if dashed else "solid",
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        fill(text, wrap),
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=COLORS["ink"],
        linespacing=1.25,
        zorder=4,
    )


def layer_panel(
    ax,
    y: float,
    height: float,
    title: str,
    subtitle: str,
    *,
    dashed: bool = False,
) -> None:
    panel = FancyBboxPatch(
        (0.055, y),
        0.89,
        height,
        boxstyle="round,pad=0.008,rounding_size=0.022",
        linewidth=1.7,
        edgecolor=COLORS["planned_accent"] if dashed else "#B9C3D2",
        facecolor=COLORS["panel"],
        linestyle=(0, (7, 5)) if dashed else "solid",
        zorder=1,
    )
    ax.add_patch(panel)
    heading_y = y + height - 0.022
    ax.text(0.078, heading_y, title, fontsize=14, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(0.078, heading_y - 0.028, subtitle, fontsize=9.2, color=COLORS["muted"], va="top")


def arrow(ax, start, end, *, color=COLORS["accent"], dashed=False, connection="arc3") -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.7,
            color=color,
            linestyle=(0, (5, 4)) if dashed else "solid",
            connectionstyle=connection,
            zorder=2,
        )
    )


def generate() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    })
    fig, ax = plt.subplots(figsize=(20, 20), dpi=180)
    fig.patch.set_facecolor(COLORS["canvas"])
    ax.set_facecolor(COLORS["canvas"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.055,
        0.968,
        "UrbanFlow AI — System Architecture",
        fontsize=24,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
    )
    ax.text(
        0.055,
        0.936,
        "Leakage-safe multi-horizon traffic-speed forecasting on the METR-LA sensor graph",
        fontsize=12,
        color=COLORS["muted"],
        va="top",
    )

    # Layer panels. Each reserves a header band before its components. Solid
    # boundaries are implemented; the dashed application boundary is approved
    # future work and is not represented as operational.
    layer_panel(ax, 0.805, 0.115, "1  Data layer", "Verified benchmark inputs and immutable provenance")
    layer_panel(ax, 0.620, 0.160, "2  Data processing layer", "Exploration and leakage-safe preparation shared by all experiments")
    layer_panel(ax, 0.475, 0.120, "3  Forecasting layer", "Comparable non-spatial models; graph structure is additional input only to DCGRU")
    layer_panel(ax, 0.240, 0.210, "4  Experiment and evaluation layer", "Validation selection, aligned finalization, frozen predictions, and comparative outputs")
    layer_panel(
        ax,
        0.080,
        0.130,
        "5  Planned application layer",
        "Tasks 09–10 — approved future work; not implemented at the technical checkpoint",
        dashed=True,
    )

    # Data layer.
    rounded_box(ax, 0.085, 0.812, 0.245, 0.035, "METR-LA traffic speeds\n34,272 × 207 at 5-minute cadence", facecolor=COLORS["data"], weight="bold", fontsize=9.8)
    rounded_box(ax, 0.377, 0.812, 0.245, 0.035, "Sensor identifiers + weighted adjacency\n207 aligned graph nodes", facecolor=COLORS["data"], weight="bold", fontsize=9.8)
    rounded_box(ax, 0.669, 0.812, 0.245, 0.035, "Provenance and integrity gate\nSources • SHA-256 • shape • cadence", facecolor=COLORS["data"], weight="bold", fontsize=9.8)

    # Processing layer, arranged in two rows to preserve large readable type.
    processing = [
        (0.085, 0.681, "Exploratory Data Analysis\ncoverage • zeros • temporal and graph structure"),
        (0.377, 0.681, "Timestamp + sensor alignment\nordered cadence and graph-node identity"),
        (0.669, 0.681, "Chronological split\n70% train • 10% validation • 20% test"),
        (0.085, 0.632, "Training-only normalization\nper-sensor statistics; no held-out fit"),
        (0.377, 0.632, "12 → 12 forecasting windows\n60-minute history to 60-minute targets"),
        (0.669, 0.632, "Known time-of-day features + masks\nfinite/nonzero primary and zero sensitivity"),
    ]
    for x, y, label in processing:
        rounded_box(ax, x, y, 0.245, 0.030, label, facecolor=COLORS["process"], fontsize=8.9, wrap=34)

    # Forecasting layer.
    model_x = [0.083, 0.253, 0.423, 0.593, 0.763]
    model_labels = [
        "Persistence",
        "Historical Average",
        "XGBoost\nsensor-local conventional ML",
        "GRU-128\ntemporal-only recurrent model",
        "Direct-head DCGRU-64\nforward + reverse random-walk diffusion (K=2)",
    ]
    for i, (x, label) in enumerate(zip(model_x, model_labels)):
        rounded_box(
            ax,
            x,
            0.485,
            0.145,
            0.038,
            label,
            facecolor=COLORS["graph"] if i == 4 else COLORS["model"],
            edgecolor=COLORS["graph_accent"] if i == 4 else COLORS["line"],
            fontsize=8.9,
            weight="bold",
            wrap=24,
        )
    # Evaluation layer: two evaluation paths merge at the aligned locked test,
    # then produce frozen predictions consumed by Task 08. Comparative outputs
    # are deliberately separate from the prediction artifacts.
    rounded_box(ax, 0.095, 0.348, 0.255, 0.030, "Deterministic baseline evaluation", facecolor=COLORS["evaluate"], weight="bold", fontsize=9.5)
    rounded_box(ax, 0.650, 0.348, 0.255, 0.030, "Learned-model training + validation-based selection", facecolor=COLORS["evaluate"], weight="bold", fontsize=9.5)
    rounded_box(ax, 0.350, 0.298, 0.300, 0.030, "Aligned locked-test finalization\nshared timestamps • sensors • horizons • masks", facecolor=COLORS["evaluate"], weight="bold", fontsize=9.4)
    arrow(ax, (0.223, 0.346), (0.410, 0.333), color=COLORS["accent"], connection="arc3,rad=-0.08")
    arrow(ax, (0.778, 0.346), (0.590, 0.333), color=COLORS["accent"], connection="arc3,rad=0.08")

    rounded_box(ax, 0.075, 0.248, 0.235, 0.030, "Frozen prediction artifacts\nmodel outputs • targets • timestamps • hashes", facecolor=COLORS["evaluate"], weight="bold", fontsize=9.2)
    rounded_box(ax, 0.383, 0.248, 0.235, 0.030, "Task 08 comparative analysis\nMAE / RMSE at +15, +30, +60 minutes", facecolor=COLORS["evaluate"], weight="bold", fontsize=9.2)
    rounded_box(ax, 0.690, 0.248, 0.235, 0.030, "Evaluation summaries and figures\nsensor • speed • temporal • bootstrap • zero sensitivity", facecolor=COLORS["evaluate"], fontsize=9.0)
    arrow(ax, (0.500, 0.296), (0.193, 0.283), color=COLORS["accent"], connection="arc3,rad=0.10")
    arrow(ax, (0.310, 0.263), (0.376, 0.263), color=COLORS["accent"])
    arrow(ax, (0.618, 0.263), (0.683, 0.263), color=COLORS["accent"])

    # Planned application layer.
    rounded_box(ax, 0.180, 0.097, 0.270, 0.042, "Task 09 — FastAPI backend\nvalidated observations and model artifacts", facecolor=COLORS["planned"], dashed=True, weight="bold", fontsize=9.6)
    rounded_box(ax, 0.550, 0.097, 0.270, 0.042, "Task 10 — Vue 3 dashboard\nreplay • sensor/model/horizon • forecast vs actual", facecolor=COLORS["planned"], dashed=True, weight="bold", fontsize=9.6)
    arrow(ax, (0.450, 0.118), (0.542, 0.118), color=COLORS["planned_accent"], dashed=True)
    ax.text(0.500, 0.132, "API communication", ha="center", va="bottom", fontsize=8.8, color=COLORS["planned_accent"])

    # Primary layer-to-layer flow uses a clear central lane.
    arrow(ax, (0.500, 0.805), (0.500, 0.780), color=COLORS["accent"])
    arrow(ax, (0.500, 0.620), (0.500, 0.595), color=COLORS["accent"])
    arrow(ax, (0.500, 0.475), (0.500, 0.450), color=COLORS["accent"])
    arrow(ax, (0.500, 0.240), (0.500, 0.210), color=COLORS["planned_accent"], dashed=True)

    # Graph-only path travels in the right margin and terminates at the DCGRU
    # support box, avoiding all model and processing text.
    graph_path = MplPath(
        [(0.622, 0.829), (0.650, 0.885), (0.955, 0.885), (0.955, 0.504)],
        [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO],
    )
    ax.add_patch(PathPatch(graph_path, fill=False, linewidth=1.7, edgecolor=COLORS["graph_accent"], zorder=2))
    arrow(ax, (0.955, 0.504), (0.915, 0.504), color=COLORS["graph_accent"])
    ax.text(
        0.954,
        0.690,
        "graph only",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=COLORS["graph_accent"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": COLORS["canvas"], "edgecolor": "none"},
        zorder=5,
    )

    # Legend and scientific guardrail.
    rounded_box(ax, 0.055, 0.018, 0.155, 0.025, "Implemented (Tasks 01–08)", facecolor="#FFFFFF", fontsize=8.5, weight="bold")
    rounded_box(ax, 0.226, 0.018, 0.155, 0.025, "Planned (Tasks 09–10)", facecolor=COLORS["planned"], fontsize=8.5, weight="bold", dashed=True)
    ax.text(
        0.415,
        0.032,
        "Solid arrows: implemented data flow   •   Dashed arrows: planned integration   •   Graph supports are supplied only to DCGRU",
        fontsize=8.8,
        color=COLORS["muted"],
        va="center",
    )

    svg_path = OUTPUT_DIR / "urbanflow-system-architecture.svg"
    png_path = OUTPUT_DIR / "urbanflow-system-architecture.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(png_path, format="png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Wrote {svg_path.name}")
    print(f"Wrote {png_path.name}")


if __name__ == "__main__":
    generate()
