import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------------
# Data
# -------------------------
K = np.array([4, 5, 6, 7, 8], dtype=int)

data = {
    "Qwen3-8B": {
        "OlympiadBench": [0.786, 0.797, 0.798, 0.798, 0.803],
        "AIME24": [0.633, 0.653, 0.663, 0.677, 0.690],
        "AIME25": [0.536, 0.540, 0.540, 0.566, 0.585],
        "AMC23":  [0.962, 0.964, 0.965, 0.965, 0.965],
        "GPQA-D": [0.520, 0.535, 0.555, 0.555, 0.566],
        "MATH":   [0.937, 0.931, 0.931, 0.939, 0.939],
    },
    "Qwen3-4B": {
        "OlympiadBench": [0.734, 0.754, 0.767, 0.767, 0.768],
        "AIME24": [0.643, 0.656, 0.663, 0.663, 0.663],
        "AIME25": [0.507, 0.510, 0.520, 0.533, 0.533],
        "AMC23":  [0.916, 0.920, 0.925, 0.925, 0.925],
        "GPQA-D": [0.535, 0.541, 0.546, 0.540, 0.546],
        "MATH":   [0.912, 0.914, 0.920, 0.922, 0.936],
    },
    "Gemini2.5": {
        "OlympiadBench": [0.747, 0.761, 0.768, 0.768, 0.768],
        "AIME24": [0.743, 0.766, 0.766, 0.766, 0.766],
        "AIME25": [0.610, 0.615, 0.624, 0.631, 0.631],
        "AMC23":  [0.960, 0.975, 0.985, 0.985, 0.989],
        "GPQA-D": [0.685, 0.710, 0.700, 0.710, 0.720],
        "MATH":   [0.918, 0.924, 0.926, 0.926, 0.928],
    },
    "R1-Distill-Llama": {
        "OlympiadBench": [0.578, 0.581, 0.583, 0.583, 0.581],
        "AIME24": [0.409, 0.414, 0.420, 0.423, 0.433],
        "AIME25": [0.319, 0.322, 0.333, 0.333, 0.333],
        "AMC23":  [0.875, 0.895, 0.905, 0.925, 0.925],
        "GPQA-D": [0.483, 0.492, 0.495, 0.505, 0.505],
        "MATH":   [0.844, 0.850, 0.848, 0.852, 0.854],
    },
}

models_in_order = ["Qwen3-8B", "Qwen3-4B", "Gemini2.5", "R1-Distill-Llama"]
datasets_order = ["OlympiadBench", "AIME24", "AIME25", "AMC23", "MATH", "GPQA-D"]

# -------------------------
# Plot Style (论文友好)
# -------------------------
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "lines.linewidth": 1.3,
    "lines.markersize": 2.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

# -------------------------
# 使用 Matplotlib 内建 prop_cycle 色彩
# -------------------------
prop_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
ds_color = {ds: prop_cycle[i % len(prop_cycle)] for i, ds in enumerate(datasets_order)}

# -------------------------
# Create Figure
# -------------------------
fig, axes = plt.subplots(2, 2, figsize=(3.25, 3.6), dpi=300, sharex=True)
axes = axes.flatten()

for ax, model in zip(axes, models_in_order):
    for ds in datasets_order:
        y = np.array(data[model][ds]) * 100
        ax.plot(K, y, marker="o", label=ds, color=ds_color[ds])
    
    ax.set_title(model, pad=2)
    ax.set_xticks(K)
    ax.set_xlim(K.min(), K.max())
    ax.tick_params(axis="y", pad=1)

    if model in ["Qwen3-8B", "Qwen3-4B"]:
        ax.set_ylim(50, 100)
    else:
        ax.set_ylim(30, 100)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

# Global labels
fig.supxlabel("Window size K", y=0.02)
fig.supylabel("Accuracy (%)", x=0.015)

# Legend
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.985),
    ncol=3,
    frameon=False,
    fontsize=7,
    handlelength=1.5,
    columnspacing=0.8,
)

# Tight layout
fig.subplots_adjust(
    left=0.17, right=0.995,
    bottom=0.12, top=0.87,
    wspace=0.22, hspace=0.24
)

# Save output
out_pdf = Path("k_sensitivity_cleaned_noseaborn.pdf")
out_png = Path("k_sensitivity_cleaned_noseaborn.png")
fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.01)
fig.savefig(out_png, bbox_inches="tight", pad_inches=0.01)
plt.close(fig)

print(f"[Saved] {out_pdf.resolve()}")
print(f"[Saved] {out_png.resolve()}")
