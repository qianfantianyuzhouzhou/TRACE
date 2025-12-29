import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
# =========================
# 6 datasets × 3 models (NO R1)
# =========================
models = ["Qwen3-8B", "Qwen3-4B", "Gemini2.5"]  # Gemini2.5-flash -> Gemini2.5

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
datasets = list(data.keys())  # exactly 6

# =========================
# Plot style (font sizes unchanged)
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

    # Prefer Chinese "黑体" if available; fall back to common sans-serif fonts
    "font.sans-serif": ["SimHei", "Heiti SC", "Microsoft YaHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

# Colors (fixed as requested)
COL_TRACE = "#E9AE38"  # ours
COL_CTS   = "#77A7BB"
COL_ACS   = "#C3C3C3"

methods = ["TRACE", "CTS", "ACS"]
method_labels = {"TRACE": "TRACE", "CTS": "CTS-only", "ACS": "ACS-only"}
method_colors = {"TRACE": COL_TRACE, "CTS": COL_CTS, "ACS": COL_ACS}

# =========================
# Compactness controls
# =========================
group_gap = 0.23   # smaller => tighter spacing between model groups
bar_width = 0.07   # narrower bars
inner_sep = 0.07   # smaller => tighter spacing within each group

x = np.arange(len(models)) * group_gap
offsets = {"TRACE": -inner_sep, "CTS": 0.0, "ACS": inner_sep}

def add_percent_labels(ax, bars, vals_percent):
    # label bars with 1 decimal percentage point (e.g., 78.4)
    for b, v in zip(bars, vals_percent):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.12,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7,   # ← 原来 9，改小
        )

def set_tight_ylim(ax, all_vals_percent, pad=0.7, min_span=2.5):
    """
    Tight y-range to highlight small differences.
    pad/min_span are in percentage points.
    """
    vmin = float(np.nanmin(all_vals_percent))
    vmax = float(np.nanmax(all_vals_percent))
    span = vmax - vmin
    span = max(span + 2 * pad, min_span)

    mid = (vmin + vmax) / 2.0
    lo = max(0.0, mid - span / 2.0)
    hi = min(100.0, mid + span / 2.0)

    ax.set_ylim(lo, hi)

# =========================
# 2×3 layout (make figure physically smaller WITHOUT changing font sizes)
# =========================
# Smaller figsize + higher dpi is a good combo for paper figures
fig, axes = plt.subplots(2, 3, figsize=(9.5, 4.6), dpi=300)
axes = axes.flatten()

for ax, ds in zip(axes, datasets):
    vals_percent = {m: np.array(data[ds][m], dtype=float) * 100 for m in methods}
    all_vals = np.concatenate([vals_percent[m] for m in methods], axis=0)

    # bars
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

    # 数据集名放到图内（顶部空白处）
    ax.text(
        0.5, 0.96, ds,
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=11
    )

    ax.set_ylabel("Accuracy (%)", fontsize=10, labelpad=2)     # 越小越靠右（靠近坐标轴）
    ax.yaxis.set_label_coords(-0.06, 0.5)         # x 越大越靠右；-0.06 可按需微调（比如 -0.05 / -0.04）


    # x 轴刻度：不斜体 + 尽量不占子图外部高度
    ax.set_xticks(x)
    ax.set_xticklabels(
        models,
        rotation=0,              # 建议先用 0，最省高度；如果你必须斜着看，再改 15
        ha="center",
        fontstyle="normal",
        fontfamily="sans-serif",
    )
    ax.tick_params(axis="x", pad=-1)  # 关键：把刻度标签往图内抬一点（减少上下子图重叠）

    # y 轴刻度数字：变小 + 更贴近纵轴
    ax.tick_params(axis="y", labelsize=7, pad=1)   # labelsize 更小；pad 越小越靠近轴（可试 0 或 -1）


    # tight y range
    set_tight_ylim(ax, all_vals_percent=all_vals, pad=0.7, min_span=2.5)

    if ds == "AMC23":
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))  # 不显示小数点


    # clean look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

# one global legend
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="upper center", ncol=3, frameon=False,
    bbox_to_anchor=(0.5, 0.985)
)

# tighter spacing between subplots (helps shrink without touching fonts)
fig.subplots_adjust(
    left=0.055, right=0.995, bottom=0.16, top=0.86,
    wspace=0.12, hspace=0.22
)

# Save
fig.savefig("ablation_6datasets_2x3_compact_small.png", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

print("[Saved] ablation_6datasets_2x3_compact_small.png")
