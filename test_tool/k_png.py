import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------------
# Data
# -------------------------
K = np.array([4, 5, 6, 7, 8], dtype=int)

data = {
    "Qwen3-8B": {
        "AIME24": [0.633, 0.653, 0.663, 0.677, 0.690],
        "AIME25": [0.536, 0.540, 0.540, 0.566, 0.585],
        "AMC23":  [0.962, 0.964, 0.965, 0.965, 0.965],
        "GPQA-D": [0.520, 0.535, 0.555, 0.555, 0.566],
        "MATH":   [0.937, 0.931, 0.931, 0.939, 0.939],
        "OlympiadBench": [0.786, 0.797, 0.798, 0.798, 0.803],
    },
    "Qwen3-4B": {
        "AIME24": [0.643, 0.656, 0.663, 0.663, 0.663],
        "AIME25": [0.507, 0.510, 0.520, 0.533, 0.533],
        "AMC23":  [0.916, 0.920, 0.925, 0.925, 0.925],
        "GPQA-D": [0.535, 0.541, 0.546, 0.540, 0.546],
        "MATH":   [0.912, 0.914, 0.920, 0.922, 0.936],
        "OlympiadBench": [0.734, 0.754, 0.767, 0.767, 0.768],
    },
    "Gemini2.5": {
        "AIME24": [0.743, 0.766, 0.766, 0.766, 0.766],
        "AIME25": [0.610, 0.615, 0.624, 0.631, 0.631],
        "AMC23":  [0.960, 0.975, 0.985, 0.985, 0.989],
        "GPQA-D": [0.685, 0.710, 0.700, 0.710, 0.720],
        "MATH":   [0.918, 0.924, 0.926, 0.926, 0.928],
        "OlympiadBench": [0.747, 0.761, 0.768, 0.768, 0.768],
    },
    "R1-Distill-Llama": {
        "AIME24": [0.409, 0.414, 0.420, 0.423, 0.433],
        "AIME25": [0.319, 0.322, 0.333, 0.333, 0.333],
        "AMC23":  [0.875, 0.895, 0.905, 0.925, 0.925],
        "GPQA-D": [0.483, 0.492, 0.495, 0.505, 0.505],
        "MATH":   [0.844, 0.850, 0.848, 0.852, 0.854],
        "OlympiadBench": [0.578, 0.581, 0.583, 0.583, 0.581],
    },
}

datasets_order = ["OlympiadBench", "AIME24", "AIME25", "AMC23", "GPQA-D", "MATH"]

# -------------------------
# Style: make axis labels + legend big
# -------------------------
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

LABEL_FZ = 16
TICK_FZ = 14
LEGEND_FZ = 16
TITLE_FZ = 14  # 你没要求改标题；单栏空间紧，标题太大更容易挤

# -------------------------
# Single-column sized figure (ACL-like)
# -------------------------
# 单栏宽 ~3.25in；2x2 + 大字体需要更高，否则必然重叠
fig_w = 3.25
fig_h = 5.0
fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h), dpi=300, sharex=True)
axes = axes.flatten()

models_in_order = ["Qwen3-8B", "Qwen3-4B", "Gemini2.5", "R1-Distill-Llama"]

# draw
for idx, model in enumerate(models_in_order):
    ax = axes[idx]
    ds_map = data[model]

    for ds in datasets_order:
        y = np.array(ds_map[ds], dtype=float) * 100.0
        ax.plot(K, y, marker="o", linewidth=1.8, markersize=3.2, label=ds)

    ax.set_title(model, fontsize=TITLE_FZ)
    ax.set_xticks(K)
    ax.tick_params(axis="both", labelsize=TICK_FZ)

    # clean look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

    # Requirement (2): remove 30-50 region for top row (Qwen3-8B / Qwen3-4B)
    if model in ["Qwen3-8B", "Qwen3-4B"]:
        ax.set_ylim(50, 100)  # "删掉" 30-50

# axis labels: show only where needed (single-column space is tight)
axes[2].set_xlabel("Window size K", fontsize=LABEL_FZ)
axes[3].set_xlabel("Window size K", fontsize=LABEL_FZ)
fig.text(0.02, 0.5, "Accuracy (%)", va="center", rotation="vertical", fontsize=LABEL_FZ)

# legend: global, but compact and readable
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="lower center",
    ncol=3,                 # 单栏太窄，6列会爆；3列更稳
    frameon=False,
    fontsize=LEGEND_FZ,
    bbox_to_anchor=(0.5, 0.02),
)

# layout tweaks for single column + big fonts
fig.subplots_adjust(
    left=0.20, right=0.98, top=0.94, bottom=0.18,
    wspace=0.35, hspace=0.40
)

out_png = Path("k_sensitivity_2x2_singlecol.png")
out_pdf = Path("k_sensitivity_2x2_singlecol.pdf")
fig.savefig(out_png, bbox_inches="tight", pad_inches=0.02)
fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

print(f"[Saved] {out_png.resolve()}")
print(f"[Saved] {out_pdf.resolve()}")
