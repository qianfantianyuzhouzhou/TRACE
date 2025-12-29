import numpy as np
import matplotlib.pyplot as plt

# =========================
# 6 datasets × 3 models (NO R1)
# =========================
models = ["Qwen3-8B", "Qwen3-4B", "Gemini2.5-flash"]

data = {
    "OlympiadBench": {
        "TRACE": [0.7843, 0.7517, 0.7707],
        "CTS":   [0.7742, 0.7383, 0.7520],
        "ACS":   [0.7676, 0.7350, 0.7490],
    },
    "AIME24": {
        "TRACE": [0.6207, 0.6900, 0.7560],
        "CTS":   [0.6207, 0.6433, 0.7010],
        "ACS":   [0.5862, 0.6233, 0.7230],
    },
    "AIME25": {
        "TRACE": [0.6136, 0.5120, 0.6667],
        "CTS":   [0.5909, 0.4100, 0.6301],
        "ACS":   [0.5455, 0.4767, 0.6330],
    },
    "AMC23": {
        "TRACE": [0.9706, 0.8889, 0.9167],
        "CTS":   [0.9606, 0.8611, 0.8611],
        "ACS":   [0.9412, 0.8611, 0.8710],
    },
    "GPQA-D": {
        "TRACE": [0.5567, 0.5361, 0.7245],
        "CTS":   [0.5412, 0.5052, 0.6939],
        "ACS":   [0.5412, 0.5206, 0.6670],
    },
    "MATH500": {
        "TRACE": [0.9517, 0.9009, 0.9105],
        "CTS":   [0.9217, 0.8905, 0.8765],
        "ACS":   [0.9257, 0.9022, 0.8820],
    },
}

datasets = list(data.keys())  # 6 datasets

# =========================
# Plot style (paper-like)
# =========================
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colors (as requested)
COL_TRACE = "#E9AE38"
COL_CTS   = "#77A7BB"
COL_ACS   = "#C3C3C3"

methods = ["TRACE", "CTS", "ACS"]
method_labels = {"TRACE": "TRACE", "CTS": "CTS-only", "ACS": "ACS-only"}
method_colors = {"TRACE": COL_TRACE, "CTS": COL_CTS, "ACS": COL_ACS}

# Narrower bars
x = np.arange(len(models))
bar_width = 0.18
offsets = {"TRACE": -bar_width, "CTS": 0.0, "ACS": bar_width}

# 2x3 layout
fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.2), dpi=220)
axes = axes.flatten()

def add_percent_labels(ax, bars, vals_percent):
    for b, v in zip(bars, vals_percent):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.15,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

def set_tight_ylim(ax, all_vals_percent, pad=0.8, min_span=3.0):
    """
    Make y-range small to highlight differences.
    - pad: add +/- pad percentage points.
    - min_span: ensure at least this span to avoid overly tight axis.
    """
    vmin = float(np.nanmin(all_vals_percent))
    vmax = float(np.nanmax(all_vals_percent))
    span = vmax - vmin
    if span < 1e-6:
        span = min_span
        vmin -= span / 2
        vmax += span / 2
    else:
        span = max(span + 2 * pad, min_span)
        mid = (vmin + vmax) / 2
        vmin = mid - span / 2
        vmax = mid + span / 2

    # Clamp to [0, 100]
    vmin = max(0.0, vmin)
    vmax = min(100.0, vmax)
    ax.set_ylim(vmin, vmax)

for ax, ds in zip(axes, datasets):
    # Convert to percent for plotting
    vals_percent = {m: np.array(data[ds][m], dtype=float) * 100 for m in methods}
    all_vals = np.concatenate([vals_percent[m] for m in methods], axis=0)

    # Bars
    for m in methods:
        bars = ax.bar(
            x + offsets[m],
            vals_percent[m],
            width=bar_width,
            label=method_labels[m],
            color=method_colors[m],
            linewidth=0,
        )
        add_percent_labels(ax, bars, vals_percent[m])

    # Titles & labels
    ax.set_title(ds)
    ax.set_ylabel("Accuracy (%)")

    # Italic x labels (like your reference figure)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right", fontstyle="italic")

    # Tight y-range (small interval) to highlight differences
    set_tight_ylim(ax, all_vals_percent=all_vals, pad=0.8, min_span=3.0)

    # Clean look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

# One global legend (top-center)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)

fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("ablation_6datasets_2x3.png", bbox_inches="tight")
plt.close(fig)

print("[Saved] ablation_6datasets_2x3.png")
