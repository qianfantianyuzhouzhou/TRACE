import matplotlib.pyplot as plt

# -----------------------
# Global style (ACL-friendly)
# -----------------------
plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "legend.fontsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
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

final_acc = 0.5431          # no early exit
single_step_acc = 0.4395    # overall single-step early-exit

# -----------------------
# Cumulative accuracy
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

# Truncate view
MAX_STEP_TO_PLOT = 30
x_plot, y_plot = zip(*[(x, y) for x, y in zip(x_vals, acc_vals) if x <= MAX_STEP_TO_PLOT])

# -----------------------
# Plot
# -----------------------
plt.figure(figsize=(8.5, 5.1))

plt.plot(
    x_plot, y_plot,
    marker='o',
    linewidth=2.2,
    label='Cumulative accuracy (single-step early exit)'
)

plt.axhline(
    final_acc,
    linestyle='--',
    linewidth=2,
    label=f'No early exit (full reasoning)'
)

plt.axhline(
    single_step_acc,
    linestyle=':',
    linewidth=2,
    label=f'Single-step early-exit (overall accuracy)'
)

plt.xlabel('Early-exit trigger step')
plt.ylabel('Accuracy')

plt.ylim(max(0.0, min(y_plot) - 0.01), 0.55)
plt.grid(True, linestyle=':')
plt.legend(frameon=False)

plt.tight_layout()
plt.savefig("early_exit_single_step_conf_cumacc_step_trunc.png", dpi=300, bbox_inches='tight')
plt.close()
