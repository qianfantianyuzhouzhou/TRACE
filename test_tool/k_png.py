import numpy as np
import matplotlib.pyplot as plt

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
datasets_display = ["Olympiad\nBench", "AIME24", "AIME25", "AMC23", "MATH", "GPQA-D"]

# ===== Font: match Fig2 (serif / Times-like) =====
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 6.4,
    "axes.labelsize": 6.4,
    "axes.titlesize": 6.6,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "axes.linewidth": 0.55,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

# delta mats
delta_mats = {}
for model in models_in_order:
    mat = []
    for ds in datasets_order:
        raw = np.array(data[model][ds], dtype=float)
        mat.append((raw - raw[0]) * 100.0)
    delta_mats[model] = np.vstack(mat)

vmin, vmax = -1.0, 6.0
cmap = "YlGnBu"

fig, axes = plt.subplots(
    2, 2,
    figsize=(3.25, 2.25),
    dpi=300,
    sharex=True,
    sharey=True
)
axes = axes.flatten()

im = None
for idx, (ax, model) in enumerate(zip(axes, models_in_order)):
    im = ax.imshow(
        delta_mats[model],
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        origin="upper",
        cmap=cmap
    )
    ax.set_title(model, pad=1.0)

    ax.set_xticks(np.arange(len(K)))
    ax.set_xticklabels(K)
    ax.set_yticks(np.arange(len(datasets_display)))
    ax.set_yticklabels(datasets_display)

    ax.set_xticks(np.arange(-.5, len(K), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(datasets_display), 1), minor=True)
    ax.grid(which="minor", linewidth=0.30, alpha=0.22)
    ax.tick_params(which="minor", bottom=False, left=False)

    # 1) Remove x-axis tick marks on the TOP row (both major & minor)
    if idx in (0, 1):
        ax.tick_params(axis="x", which="both", bottom=False, top=False, length=0)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# 3) Move "Window size K" upward a bit
fig.supxlabel("Window size K", y=0.055, fontsize=6.4)
fig.supylabel("Dataset", x=0.02, fontsize=6.4)

fig.subplots_adjust(
    left=0.25,
    right=0.85,
    bottom=0.17,
    top=0.92,
    wspace=0.22,
    hspace=0.12
)

cax = fig.add_axes([0.87, 0.26, 0.028, 0.52])
cbar = fig.colorbar(im, cax=cax)
cbar.set_label("Δ Accuracy vs. K=4 (%)", fontsize=6.2, labelpad=5)
cbar.ax.tick_params(labelsize=6.0)
cbar.outline.set_linewidth(0.55)
cbar.set_ticks([-1, 0, 1, 2, 3, 4, 5, 6])

out_png = "/mnt/data/k_sensitivity_delta_heatmap_serif_compact.png"
out_pdf = "/mnt/data/k_sensitivity_delta_heatmap_serif_compact.pdf"
fig.savefig(out_png, bbox_inches="tight", pad_inches=0.01)
fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.01)
plt.close(fig)

out_png, out_pdf
