import matplotlib.pyplot as plt

# Data: first high-conf (>=0.75) step distribution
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

final_acc = 0.5431
first_step_acc = 0.4382

# Compute cumulative accuracy over sorted steps
steps = sorted(set(correct_counts.keys()) | set(wrong_counts.keys()))

cum_correct = 0
cum_total = 0
x_vals = []
acc_vals = []

for s in steps:
    c = correct_counts.get(s, 0)
    w = wrong_counts.get(s, 0)
    cum_correct += c
    cum_total += (c + w)
    if cum_total > 0:
        x_vals.append(s)
        acc_vals.append(cum_correct / cum_total)

# View truncation for readability: show only steps <= 30
MAX_STEP_TO_PLOT = 30
x_plot = []
y_plot = []
for x, y in zip(x_vals, acc_vals):
    if x <= MAX_STEP_TO_PLOT:
        x_plot.append(x)
        y_plot.append(y)

# Plot
plt.figure(figsize=(8.5, 5.2))
plt.plot(
    x_plot, y_plot,
    marker='o',
    linewidth=2,
    label='Cumulative accuracy of early stop (first conf ≥ 0.75)'
)

plt.axhline(final_acc, linestyle='--', linewidth=2, label=f'Full reasoning acc = {final_acc:.3f}')
plt.axhline(first_step_acc, linestyle=':', linewidth=2, label=f'Overall early-stop acc = {first_step_acc:.3f}')

plt.xlabel('First high-confidence step (conf ≥ 0.75)')
plt.ylabel('Cumulative accuracy (steps ≤ k)')
plt.title('DeepSeek-R1-Distill-Llama-8B on Hard Math Problems\n'
          'Single-step high-confidence early stop is noisy (view truncated at step ≤ 30)')
plt.grid(True, linestyle=':')
plt.legend()

# Annotate that outliers exist but are not shown
outliers = [s for s in steps if s > MAX_STEP_TO_PLOT]
if outliers:
    plt.text(
        0.99, 0.02,
        f'Note: steps > {MAX_STEP_TO_PLOT} exist (e.g., {", ".join(map(str, sorted(outliers)[:3]))}, ...), omitted for clarity',
        transform=plt.gca().transAxes,
        ha='right', va='bottom',
        fontsize=9
    )

plt.tight_layout()

output_path = "early_stop_cumulative_accuracy_truncated.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()
