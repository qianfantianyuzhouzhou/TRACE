import matplotlib.pyplot as plt

# -----------------------
# Global style (paper/ACL-friendly)
# -----------------------
plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "legend.fontsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "lines.markersize": 6,
})

# -----------------------
# Data
# -----------------------
correct_counts = {
    0: 44, 1: 31, 2: 22, 3: 20, 4: 12, 5: 7, 6: 11, 7: 4, 8: 9,
    9: 1, 10: 3, 11: 4, 13: 2, 14: 1, 15: 1, 16: 2, 17: 1, 18: 1,
    19: 1, 21: 1, 22: 1, 27: 1, 29: 1, 30: 1, 32: 1, 78: 1, 90: 1
}
wrong_counts = {
    0: 52, 1: 29, 2: 18, 3: 20, 4: 15, 5: 11, 6: 10, 7: 5, 8: 5,
    9: 9, 10: 7, 11: 7, 12: 7, 13: 2, 14: 5, 15: 4, 16: 1, 17: 2,
    18: 3, 19: 1, 20: 2, 21: 2, 22: 3, 23: 2, 24: 1, 25: 3, 26: 1,
    27: 2, 28: 2, 30: 1
}

# Reference accuracies
no_early_exit_acc = 0.5431       # full reasoning (no early exit)
single_step_overall_acc = 0.4395 # overall accuracy under single-step early-exit

# -----------------------
# Compute cumulative accuracy by trigger step
# -----------------------
steps = sorted(set(correct_counts.keys()) | set(wrong_counts.keys()))
cum_correct, cum_total = 0, 0
x_vals, acc_vals = [], []

for s in steps:
    c = correct_counts.get(s, 0)
    w = wrong_counts.get(s, 0)
    cum_correct += c
    cum_total += (c + w)
    if cum_total > 0:
        x_vals.append(s)
        acc_vals.append(cum_correct / cum_total)

# -----------------------
# Truncate view (avoid long tail like 78/90)
# -----------------------
MAX_STEP_TO_PLOT = 30
x_plot, y_plot = zip(*[(x, y) for x, y in zip(x_vals, acc_vals) if x <= MAX_STEP_TO_PLOT])

# -----------------------
# Plot
# -----------------------
fig, ax = plt.subplots(figsize=(8.8, 5.4))

ax.plot(
    x_plot, y_plot,
    marker='o',
    linewidth=2.4,
    label='Cumulative accuracy (single-step early exit)'
)

# Horizontal references
ax.axhline(
    no_early_exit_acc,
    linestyle='--',
    linewidth=2.2,
    label=f'No early exit (full reasoning): {no_early_exit_acc:.3f}'
)
ax.axhline(
    single_step_overall_acc,
    linestyle=':',
    linewidth=2.2,
    label=f'Single-step early-exit (overall): {single_step_overall_acc:.3f}'
)

# Labels
ax.set_xlabel('Early-exit trigger step')
ax.set_ylabel('Accuracy')

# Y-limits (avoid "empty" look + keep your 0.55 ceiling)
ymin = min(y_plot)
ax.set_ylim(max(0.0, ymin - 0.05), 0.55)

# X-limits with small padding
ax.set_xlim(min(x_plot) - 0.5, max(x_plot) + 0.5)

# Grid
ax.grid(True, linestyle=':', linewidth=1.0, alpha=0.8)

# Legend with white box (as you asked)
ax.legend(
    frameon=True,
    facecolor='white',
    edgecolor='black',   # 如果你不想要边框，可改成 'none'
    framealpha=0.95,
    fancybox=False
)

fig.tight_layout()
out = "early_exit_single_step_conf_cumacc_step_trunc.png"
fig.savefig(out, dpi=300, bbox_inches='tight')
plt.close(fig)

print(f"Saved: {out}")
