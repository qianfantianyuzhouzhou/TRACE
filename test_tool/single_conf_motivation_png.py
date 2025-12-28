import matplotlib.pyplot as plt

# -----------------------
# Global style (paper-friendly, larger fonts as requested)
# -----------------------
plt.rcParams.update({
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "legend.fontsize": 15,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "lines.markersize": 6,
})

# -----------------------
# Data (from your pasted results)
# -----------------------
# Early-stop correctness = first-entry correctness at the trigger step
early_correct = {
    0: 44, 1: 31, 2: 22, 3: 20, 4: 12, 5: 7, 6: 11, 7: 4, 8: 9, 9: 1, 10: 3, 11: 4,
    13: 2, 14: 1, 15: 1, 16: 2, 17: 1, 18: 1, 19: 1, 21: 1, 22: 1, 27: 1, 29: 1,
    30: 1, 32: 1, 78: 1, 90: 1
}
early_wrong = {
    0: 52, 1: 29, 2: 18, 3: 20, 4: 15, 5: 11, 6: 10, 7: 5, 8: 5, 9: 9, 10: 7,
    11: 7, 12: 7, 13: 2, 14: 5, 15: 4, 16: 1, 17: 2, 18: 3, 19: 1, 20: 2, 21: 2,
    22: 3, 23: 2, 24: 1, 25: 3, 26: 1, 27: 2, 28: 2, 30: 1, 32: 1, 38: 1, 39: 1,
    43: 1, 54: 1, 56: 1, 60: 1, 62: 1, 66: 2, 68: 1, 88: 1
}

# No-early-stop correctness = FINAL correctness (group[-1]) conditioned on the same trigger step
final_correct = {
    0: 66, 1: 39, 2: 26, 3: 23, 4: 13, 5: 7, 6: 14, 7: 5, 8: 10, 9: 2, 10: 3, 11: 5,
    12: 1, 13: 2, 14: 1, 15: 1, 16: 2, 17: 1, 18: 1, 19: 1, 20: 1, 21: 1, 22: 1,
    27: 2, 29: 1, 30: 1, 32: 1, 78: 1, 90: 1
}
final_wrong = {
    0: 30, 1: 21, 2: 14, 3: 17, 4: 14, 5: 11, 6: 7, 7: 4, 8: 4, 9: 8, 10: 7, 11: 6,
    12: 6, 13: 2, 14: 5, 15: 4, 16: 1, 17: 2, 18: 3, 19: 1, 20: 1, 21: 2, 22: 3, 23: 2,
    24: 1, 25: 3, 26: 1, 27: 1, 28: 2, 30: 1, 32: 1, 38: 1, 39: 1, 43: 1, 54: 1, 56: 1,
    60: 1, 62: 1, 66: 2, 68: 1, 88: 1
}

# -----------------------
# Compute cumulative accuracy curves by trigger step
# -----------------------
steps = sorted(set(early_correct) | set(early_wrong) | set(final_correct) | set(final_wrong))

def cumulative_curve(correct_map, wrong_map, steps_sorted):
    cum_c, cum_t = 0, 0
    xs, ys = [], []
    for s in steps_sorted:
        c = correct_map.get(s, 0)
        w = wrong_map.get(s, 0)
        cum_c += c
        cum_t += (c + w)
        if cum_t > 0:
            xs.append(s)
            ys.append(cum_c / cum_t)
    return xs, ys

x_early, y_early = cumulative_curve(early_correct, early_wrong, steps)
x_final, y_final = cumulative_curve(final_correct, final_wrong, steps)

# -----------------------
# Truncate view (avoid long tail like 78/90)
# -----------------------
MAX_STEP_TO_PLOT = 30
x_early_plot, y_early_plot = zip(*[(x, y) for x, y in zip(x_early, y_early) if x <= MAX_STEP_TO_PLOT])
x_final_plot, y_final_plot = zip(*[(x, y) for x, y in zip(x_final, y_final) if x <= MAX_STEP_TO_PLOT])

# -----------------------
# Plot (two lines only; requested colors)
# -----------------------
fig, ax = plt.subplots(figsize=(9.2, 5.6))

# No early stop (full reasoning; using FINAL correctness curve)
ax.plot(
    x_final_plot, y_final_plot,
    marker='o',
    linewidth=2.6,
    color="#AB84B6",
    label="No early-stop (full reasoning)"
)

# Early stop (single-step early exit; using first-entry correctness curve)
ax.plot(
    x_early_plot, y_early_plot,
    marker='o',
    linewidth=2.6,
    color="#E4E45F",
    label="Early-stop (single-step)"
)

ax.set_xlabel("Early-stop trigger step")
ax.set_ylabel("Cumulative accuracy")

# Limits with small padding
ax.set_xlim(min(min(x_final_plot), min(x_early_plot)) - 0.5, MAX_STEP_TO_PLOT + 0.5)

ymin = min(min(y_final_plot), min(y_early_plot))
ymax = max(max(y_final_plot), max(y_early_plot))
ax.set_ylim(max(0.0, ymin - 0.05), min(1.0, ymax + 0.03))

# Grid (paper style)
ax.grid(True, linestyle=":", linewidth=1.0, alpha=0.8)

# Legend: white box
ax.legend(
    frameon=True,
    facecolor="white",
    edgecolor="black",
    framealpha=0.95,
    fancybox=False
)

fig.tight_layout()
out = "/mnt/data/early_stop_vs_no_early_stop_cumacc.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Saved: {out}")
