import matplotlib.pyplot as plt

# 数据：first high-conf (>=0.75) 的 step 分布
correct_counts = {
    0: 44, 1: 34, 2: 22, 3: 20, 4: 12, 5: 7, 6: 11, 7: 4, 8: 9,
    9: 1, 10: 3, 11: 4, 13: 2, 14: 1, 15: 1, 16: 2, 17: 1, 18: 1,
    19: 1, 21: 1, 22: 1, 27: 1, 29: 1, 30: 1, 32: 1, 78: 1, 90: 1
}

wrong_counts = {
    0: 52, 1: 26, 2: 18, 3: 20, 4: 15, 5: 11, 6: 10, 7: 5, 8: 5,
    9: 9, 10: 7, 11: 7, 12: 7, 13: 2, 14: 5, 15: 4, 16: 1, 17: 2,
    18: 3, 19: 1, 20: 2, 21: 2, 22: 3, 23: 2, 24: 1, 25: 3, 26: 1,
    27: 2, 28: 2, 30: 1
}

# 模型整体准确率 & 高置信早停整体准确率
final_acc = 0.5431
first_step_acc = 0.4382

# 所有出现过的 step，排序
steps = sorted(set(correct_counts.keys()) | set(wrong_counts.keys()))

# 计算累计准确率
cum_correct = 0
cum_total = 0
x_vals = []
acc_vals = []

for s in steps:
    c = correct_counts.get(s, 0)
    w = wrong_counts.get(s, 0)
    cum_correct += c
    cum_total += (c + w)
    if cum_total == 0:
        continue
    x_vals.append(s)
    acc_vals.append(cum_correct / cum_total)

# ---- 画图 ----
plt.figure(figsize=(8, 5))
plt.plot(
    x_vals,
    acc_vals,
    marker='o',
    linewidth=2,
    label='Cumulative accuracy of first high-conf (≥0.75)'
)

# 参考线
plt.axhline(
    final_acc,
    linestyle='--',
    linewidth=2,
    label=f'Final accuracy = {final_acc:.3f}'
)
plt.axhline(
    first_step_acc,
    linestyle=':',
    linewidth=2,
    label=f'Overall early-stop accuracy = {first_step_acc:.3f}'
)

plt.xlabel('First high-confidence step (≥ 0.75)')
plt.ylabel('Accuracy up to this step')
plt.title(
    'DeepSeek-R1-Distill-Llama-8B on Hard Math Problems\n'
    'Accuracy of early stopping at first high-confidence step'
)

plt.legend()
plt.grid(True, linestyle=':')

plt.tight_layout()

# 保存到当前目录
output_path = "early_stop_cumulative_accuracy.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Figure saved to ./{output_path}")
