import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------------
# Data (from your message)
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
datasets_order = ["OlympiadBench", "AIME24", "AIME25", "AMC23", "GPQA-D", "MATH"]

# -------------------------
# Style (match your ablation style)
# -------------------------
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.sans-serif": ["SimHei", "Heiti SC", "Microsoft YaHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

# ===== colors from matplotlib cycle =====
prop_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
if not prop_cycle:
    prop_cycle = ["C0", "C1", "C2", "C3", "C4", "C5"]

# 保证每个数据集颜色在所有子图里一致
ds_color = {ds: prop_cycle[i % len(prop_cycle)] for i, ds in enumerate(datasets_order)}

# -------------------------
# Figure: single-column 2x2
# -------------------------
fig, axes = plt.subplots(2, 2, figsize=(3.25, 4.10), dpi=300, sharex=True)
axes = axes.flatten()

for ax, model in zip(axes, models_in_order):
    ds_map = data[model]

    for ds in datasets_order:
        y = np.array(ds_map[ds], dtype=float) * 100.0
        ax.plot(
            K, y,
            marker="o",
            linewidth=1.6,
            markersize=3.0,
            label=ds,
            color=ds_color[ds],   # ✅ 使用 prop_cycle 颜色
        )

    ax.set_title(model, pad=1)

    ax.set_xticks(K)
    ax.set_xlim(K.min(), K.max())

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

    if model in ["Qwen3-8B", "Qwen3-4B"]:
        ax.set_ylim(50, 100)
    else:
        ax.set_ylim(30, 100)

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="y", pad=1)

fig.supxlabel("Window size K", y=0.04)
fig.supylabel("Accuracy (%)", x=0.03)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="upper center",
    bbox_to_anchor=(0.55, 0.975),
    ncol=3,
    frameon=False,
    fontsize=9,
    handlelength=1.6,
    columnspacing=0.9,
)

fig.subplots_adjust(
    left=0.18, right=0.995,
    bottom=0.14, top=0.82,
    wspace=0.26,
    hspace=0.28
)

out_pdf = Path("k_sensitivity_2x2_singlecol_compact_cyclecolor.pdf")
out_png = Path("k_sensitivity_2x2_singlecol_compact_cyclecolor.png")
fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
fig.savefig(out_png, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

print(f"[Saved] {out_pdf.resolve()}")
print(f"[Saved] {out_png.resolve()}")
