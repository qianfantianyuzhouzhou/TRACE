import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# 1) Data: 4 datasets
#    统一：每个数据集都给 3 个 method 的 acc（list长度=模型数）
# -------------------------
models = ["R1-distill-llama", "Qwen3-8B", "Qwen3-4B", "Gemini-2.5"]  # 你也可以删成 3 个模型
# 如果你只有 3 个模型，就把 models 改成 ["Qwen3-8B","Qwen3-4B","Gemini"]，并同步改数组长度

data = {
    # 这里用你给的 OlympiadBench（注意你原来没 R1，这里我先填占位，你自己替换）
    "OlympiadBench": {
        "TRACE":   [0.4261, 0.7843, 0.7517, 0.7707],
        "CTS":     [0.4119, 0.7742, 0.7383, 0.7520],
        "ACS":     [0.4261, 0.7676, 0.7350, 0.7490],
    },
    # 下面四个数据集你按你的消融结果填
    "AIME24": {
        "TRACE": [0.4138, 0.6207, 0.6900, 0.7560],
        "CTS":   [0.4138, 0.6207, 0.6433, 0.7010],
        "ACS":   [0.3793, 0.5862, 0.6233, 0.7230],
    },
    "AIME25": {
        "TRACE": [0.2400, 0.6136, 0.5120, 0.6667],
        "CTS":   [0.2400, 0.5909, 0.4100, 0.6301],
        "ACS":   [0.2400, 0.5455, 0.4767, 0.6330],
    },
    "GPQA-D": {
        "TRACE": [0.5145, 0.5567, 0.5361, 0.7245],
        "CTS":   [0.5087, 0.5412, 0.5052, 0.6939],
        "ACS":   [0.4971, 0.5412, 0.5206, 0.6670],
    },
}

# 想换成 AMC23 / MATH 也行：把上面 key 改掉即可
datasets = list(data.keys())[:4]  # 确保正好 4 个

# -------------------------
# 2) Plot config
# -------------------------
methods = ["TRACE", "CTS", "ACS"]
labels = {"TRACE": "TRACE (ACS+CTS)", "CTS": "CTS-only", "ACS": "ACS-only"}

# 更像论文图的字号（你可以再调）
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

fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.2), dpi=200)
axes = axes.flatten()

x = np.arange(len(models))
width = 0.26
offsets = {"TRACE": -width, "CTS": 0.0, "ACS": width}

def bar_label_percent(ax, rects, values):
    """柱顶标注百分比；跳过 NaN"""
    for r, v in zip(rects, values):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        ax.text(
            r.get_x() + r.get_width() / 2,
            r.get_height() + 0.8,     # 这里用百分比，所以+0.8表示0.8%
            f"{v*100:.0f}%",          # 你也可以改成 {:.1f}% 显示一位小数
            ha="center",
            va="bottom",
            fontsize=9,
        )

# -------------------------
# 3) Draw subplots
# -------------------------
for ax, ds in zip(axes, datasets):
    ax.set_title(ds)

    # 转成百分比显示（y轴0-100）
    vals = {m: np.array(data[ds][m], dtype=float) * 100 for m in methods}

    for m in methods:
        rects = ax.bar(
            x + offsets[m],
            vals[m],
            width,
            label=labels[m],
        )
        # bar labels（显示整数百分比）
        bar_label_percent(ax, rects, np.array(data[ds][m], dtype=float))

    # x 轴标签：斜体 + 轻微旋转（更像你截图）
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontstyle="italic", rotation=20, ha="right")

    # y 轴：百分比
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)

    # 右图风格：干净一点
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

# -------------------------
# 4) One legend for whole figure
# -------------------------
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, ncol=3, loc="upper center", frameon=False)

fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig("ablation_2x2.png", bbox_inches="tight")
plt.close(fig)

print("[Saved] ablation_2x2.png")
