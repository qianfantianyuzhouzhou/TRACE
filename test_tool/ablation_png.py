import numpy as np
import matplotlib.pyplot as plt

# Data (OlympiadBench; only examples where early exit is triggered)
models = ["Qwen3-8B", "Qwen3-4B", "Gemini"]
acc_ours =     [0.7843, 0.7517, 0.7707]  # (ACS + CTS)
acc_cts_only = [0.7742, 0.7383, 0.7520]  # CTS-only
acc_acs_only = [0.7676, 0.7350, 0.7490]  # ACS-only

x = np.arange(len(models))
width = 0.26

fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)

ax.bar(x - width, acc_ours, width, label="(ACS + CTS)")
ax.bar(x,         acc_cts_only, width, label="CTS-only")
ax.bar(x + width, acc_acs_only, width, label="ACS-only")

ax.set_xlabel("Model")
ax.set_ylabel("Accuracy")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0.70, 0.82)  # adjust if you want more/less headroom
ax.legend(frameon=False)

# Optional: add value labels on bars
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)

fig.tight_layout()
fig.savefig("ablation.png", bbox_inches="tight")
