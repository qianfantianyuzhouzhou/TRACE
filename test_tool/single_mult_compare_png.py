import matplotlib.pyplot as plt

# =========================
# Data (from your OVERALL results)
# =========================
baseline_tokens = 8662.0
baseline_acc = 0.8492

oracle_tokens = 4523.7
oracle_acc = 0.8917

# single-step confidence
tokens_single = [
    3395.5, 3874.1, 4438.5, 5041.1, 5650.4,
    6229.6, 6815.2, 7359.8, 7709.3
]
acc_single = [
    0.6857, 0.7062, 0.7289, 0.7460, 0.7700,
    0.7851, 0.8001, 0.8132, 0.8248
]

# multi-step (k=7, alpha=0.7)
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
# 1. Overview figure
# =========================
plt.figure(figsize=(6, 5))

plt.plot(
    x_single, acc_single, "o-",
    label="Single-step confidence", linewidth=2
)
plt.plot(
    x_multi, acc_multi, "o-",
    label="Multi-step (k=7, α=0.7)", linewidth=2
)

plt.scatter(
    [1.0], [baseline_acc],
    marker="x", s=80, label="Baseline", zorder=5
)
plt.scatter(
    [x_oracle], [oracle_acc],
    marker="*", s=120, label="Oracle (first correct)", zorder=5
)

plt.xlabel("Relative Tokens (fraction of baseline)")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

overview_path = "compare_overview.png"
plt.savefig(overview_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"[Saved] {overview_path}")

# =========================
# 2. Zoom-in figure (key region)
# =========================
plt.figure(figsize=(6, 5))

plt.plot(
    x_single, acc_single, "o-",
    label="Single-step confidence", linewidth=2
)
plt.plot(
    x_multi, acc_multi, "o-",
    label="Multi-step (k=7, α=0.7)", linewidth=2
)

plt.scatter(
    [1.0], [baseline_acc],
    marker="x", s=80, label="Baseline", zorder=5
)
plt.scatter(
    [x_oracle], [oracle_acc],
    marker="*", s=120, label="Oracle (first correct)", zorder=5
)

plt.xlabel("Relative Tokens (fraction of baseline)")
plt.ylabel("Accuracy")

# 🔑 Zoom-in range: where your method actually operates
plt.xlim(0.70, 0.92)
plt.ylim(0.80, 0.87)

plt.legend()
plt.grid(True)

zoom_path = "compare_zoom.png"
plt.savefig(zoom_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"[Saved] {zoom_path}")
