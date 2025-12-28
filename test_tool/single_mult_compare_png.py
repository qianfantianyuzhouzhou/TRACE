import matplotlib.pyplot as plt

# =========================
# Global style (paper-friendly)
# =========================
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 2.2,
    "lines.markersize": 6,
})

# =========================
# Data
# =========================
baseline_tokens = 8662.0
baseline_acc = 0.8492

oracle_tokens = 4523.7
oracle_acc = 0.8817

tokens_single = [
    3395.5, 3874.1, 4438.5, 5041.1, 5650.4,
    6229.6, 6815.2, 7359.8, 7709.3
]
acc_single = [
    0.6857, 0.7062, 0.7289, 0.7460, 0.7700,
    0.7851, 0.8001, 0.8132, 0.8248
]

tokens_multi = [
    6348.5, 6516.3, 6617.9, 6733.2, 6928.5,
    7083.9, 7191.9, 7363.1, 7780.0
]
acc_multi = [
    0.8115, 0.8163, 0.8225, 0.8245, 0.8293,
    0.8341, 0.8396, 0.8417, 0.8465
]

# =========================
# Convert to relative tokens
# =========================
x_single = [t / baseline_tokens for t in tokens_single]
x_multi = [t / baseline_tokens for t in tokens_multi]
x_oracle = oracle_tokens / baseline_tokens

# =========================
# Single-column overview figure
# =========================
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7,   # ⬅️ legend 更小
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 2.2,
    "lines.markersize": 5,  # ⬅️ 点稍微小一点
})

plt.figure(figsize=(3.3, 2.8))

# Single-step confidence: solid markers
plt.plot(
    x_single, acc_single,
    marker="o",
    linestyle="-",
    label="Single-step confidence",
    markeredgewidth=1.5
)

# TRACE: hollow markers
plt.plot(
    x_multi, acc_multi,
    marker="o",
    linestyle="-",
    label="TRACE",
    markerfacecolor="none",
    markeredgewidth=2.0
)

plt.scatter(
    [1.0], [baseline_acc],
    marker="x", s=70, label="Baseline", zorder=5
)
plt.scatter(
    [x_oracle], [oracle_acc],
    marker="*", s=120, label="Oracle (first correct)", zorder=5
)

plt.xlabel("Relative tokens (fraction of baseline)")
plt.ylabel("Accuracy")

plt.xlim(0.35, 1.02)  # ⬅️ 拉开横轴

plt.legend(loc="lower right", frameon=True)
plt.grid(True, linewidth=0.5, alpha=0.6)


plt.tight_layout()
overview_path = "compare_overview.png"
plt.savefig(overview_path, dpi=300)
plt.close()

print(f"[Saved] {overview_path}")
