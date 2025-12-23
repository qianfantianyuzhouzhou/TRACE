import os
import json
import re
from collections import defaultdict
from statistics import mean

import os
import sys

# ===== FIX IMPORT PATH =====
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from ..utils.grader import math_equal

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
MIN_STEPS = 3

# 如果 early_stop_dict 的 value 是 1-based step index，改成 True
STOP_INDEX_IS_ONE_BASED = False

# -----------------------
# 你指定的：每个数据集使用固定的一组参数
# 注意：key 必须和 BASE_DIR 下的数据集目录名一致
# -----------------------
CONFIG = {
    "olympiadbench_maths_en": {
        "single": {"thr": 0.85, "K": 6},
        "ours":   {"k": 6, "alpha": 0.3, "thr": 0.80},
    },
    "math": {
        "single": {"thr": 0.85, "K": 7},
        "ours":   {"k": 7, "alpha": 0.3, "thr": 0.80},
    },
    "amc": {
        "single": {"thr": 0.80, "K": 6},
        "ours":   {"k": 4, "alpha": 0.5, "thr": 0.70},
    },
    "aime25": {
        "single": {"thr": 0.85, "K": 6},
        "ours":   {"k": 6, "alpha": 0.5, "thr": 0.70},
    },
    "aime24": {
        "single": {"thr": 0.80, "K": 6},
        "ours":   {"k": 6, "alpha": 0.7, "thr": 0.70},
    },
    # GPQA 不在这里 => 自动跳过
}

# ---------------- patterns ----------------
PAT_SINGLE = re.compile(r"^step_0_high_conf_over_([0-9]*\.?[0-9]+)$")
PAT_OURS = re.compile(r"^ans_freq_conf_score_over_([0-9]*\.?[0-9]+)_k(\d+)_alpha([0-9]*\.?[0-9]+)$")


def normalize_to_groups(obj):
    if isinstance(obj, list):
        if len(obj) > 0 and isinstance(obj[0], list):
            return obj
        if len(obj) == 0 or isinstance(obj[0], dict):
            return [obj]
    return []


def iter_split_steps_files(base_dir):
    """
    只统计 CONFIG 里出现的数据集目录；
    你之前只保留包含 lama 的模型 & 排除 nothinking，我这里延续这个筛选。
    """
    for ds_name in os.listdir(base_dir):
        if ds_name not in CONFIG:
            continue
        ds_path = os.path.join(base_dir, ds_name)
        if not os.path.isdir(ds_path):
            continue

        for model_name in os.listdir(ds_path):
            if "nothinking" in model_name:
                continue
            if "lama" not in model_name:
                continue

            model_path = os.path.join(ds_path, model_name)
            if not os.path.isdir(model_path):
                continue

            fpath = os.path.join(model_path, "split_steps.jsonl")
            if os.path.isfile(fpath):
                yield ds_name, model_name, fpath


def safe_stop_idx(raw_idx):
    try:
        idx = int(raw_idx)
    except Exception:
        return None
    if STOP_INDEX_IS_ONE_BASED:
        idx -= 1
    return idx if idx >= 0 else None


def get_answer(step):
    if not isinstance(step, dict):
        return None
    return step.get("answer", None)


def answer_consistency_against_stop(group, stop_idx, K):
    """
    Consistency@K: 在窗口 [max(0, stop_idx-K+1), stop_idx] 内，
    与 stop_idx 的答案相同的比例（用 math_equal 判断）
    """
    if stop_idx is None or stop_idx < 0 or stop_idx >= len(group):
        return None

    a_stop = get_answer(group[stop_idx])
    if a_stop is None:
        return None

    start = max(0, stop_idx - K + 1)
    window = group[start: stop_idx + 1]
    if not window:
        return None

    same = 0
    total = 0
    for step in window:
        a = get_answer(step)
        if a is None:
            continue
        total += 1
        try:
            if math_equal(a, a_stop):
                same += 1
        except Exception:
            pass

    if total == 0:
        return None
    return same / total


def summarize(vals):
    if not vals:
        return None
    vals_sorted = sorted(vals)
    n = len(vals_sorted)

    def q(p):
        idx = int(round(p * (n - 1)))
        idx = max(0, min(n - 1, idx))
        return vals_sorted[idx]

    return {
        "n": n,
        "mean": sum(vals_sorted) / n,
        "p25": q(0.25),
        "p50": q(0.50),
        "p75": q(0.75),
    }


def main():
    # 收集每个数据集的原始 consistency 值
    single_vals_by_ds = defaultdict(list)
    ours_vals_by_ds = defaultdict(list)

    meta = defaultdict(lambda: {"kept": 0, "skipped_short": 0})

    file_idx = 0
    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        file_idx += 1
        print(f"[{file_idx:04d}] reading {ds_name} | {model_name}")

        target_single_thr = float(CONFIG[ds_name]["single"]["thr"])
        target_single_K = int(CONFIG[ds_name]["single"]["K"])

        target_ours_thr = float(CONFIG[ds_name]["ours"]["thr"])
        target_ours_k = int(CONFIG[ds_name]["ours"]["k"])
        target_ours_alpha = float(CONFIG[ds_name]["ours"]["alpha"])

        with open(fpath, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue

                for group in normalize_to_groups(obj):
                    if not group or len(group) < MIN_STEPS:
                        meta[ds_name]["skipped_short"] += 1
                        continue
                    meta[ds_name]["kept"] += 1

                    last = group[-1]
                    if not isinstance(last, dict):
                        continue
                    es = last.get("early_stop_dict", None)
                    if not isinstance(es, dict) or not es:
                        continue

                    # 对于一题：如果同一规则出现多次（一般不会），只取最早 stop（更合理）
                    best_single_stop = None
                    best_ours_stop = None

                    for key, raw_idx in es.items():
                        stop_idx = safe_stop_idx(raw_idx)
                        if stop_idx is None or stop_idx >= len(group):
                            continue

                        m = PAT_SINGLE.match(key)
                        if m:
                            thr = float(m.group(1))
                            if abs(thr - target_single_thr) < 1e-9:
                                if (best_single_stop is None) or (stop_idx < best_single_stop):
                                    best_single_stop = stop_idx
                            continue

                        m = PAT_OURS.match(key)
                        if m:
                            thr = float(m.group(1))
                            k = int(m.group(2))
                            alpha = float(m.group(3))
                            if (abs(thr - target_ours_thr) < 1e-9 and
                                k == target_ours_k and
                                abs(alpha - target_ours_alpha) < 1e-9):
                                if (best_ours_stop is None) or (stop_idx < best_ours_stop):
                                    best_ours_stop = stop_idx
                            continue

                    # 计算并收集 consistency
                    if best_single_stop is not None:
                        c = answer_consistency_against_stop(group, best_single_stop, target_single_K)
                        if c is not None:
                            single_vals_by_ds[ds_name].append(c)

                    if best_ours_stop is not None:
                        c = answer_consistency_against_stop(group, best_ours_stop, target_ours_k)
                        if c is not None:
                            ours_vals_by_ds[ds_name].append(c)

    # -------- 打印统计（按你给的格式）--------
    print("\n==================== Boxplot stats (raw consistency) ====================\n")
    for ds_name in CONFIG.keys():
        kept = meta[ds_name]["kept"]
        skipped = meta[ds_name]["skipped_short"]
        print(f"[{ds_name}] kept={kept}, skipped_short={skipped}")

        svals = single_vals_by_ds.get(ds_name, [])
        ovals = ours_vals_by_ds.get(ds_name, [])

        ss = summarize(svals)
        oo = summarize(ovals)

        if ss is None:
            print("  single-step: no matched triggers")
        else:
            cfg = CONFIG[ds_name]["single"]
            print("  single-step (key=step_0_high_conf_over_thr): "
                  f"thr={cfg['thr']:.2f}, K={cfg['K']} | "
                  f"n={ss['n']}, mean={ss['mean']:.4f}, p25={ss['p25']:.4f}, p50={ss['p50']:.4f}, p75={ss['p75']:.4f}")

        if oo is None:
            print("  ours: no matched triggers")
        else:
            cfg = CONFIG[ds_name]["ours"]
            print("  ours (key=ans_freq_conf_score_over_thr_k_alpha): "
                  f"thr={cfg['thr']:.2f}, k={cfg['k']}, alpha={cfg['alpha']:.1f} | "
                  f"n={oo['n']}, mean={oo['mean']:.4f}, p25={oo['p25']:.4f}, p50={oo['p50']:.4f}, p75={oo['p75']:.4f}")

        print()

    # -------- 画箱线图 --------
    # 用 matplotlib 的默认风格（不手动指定颜色，符合你之前的约束/审稿偏好）
    import matplotlib.pyplot as plt

    # 只画有数据的 dataset
    plot_datasets = []
    for ds_name in CONFIG.keys():
        if len(single_vals_by_ds.get(ds_name, [])) > 0 and len(ours_vals_by_ds.get(ds_name, [])) > 0:
            plot_datasets.append(ds_name)

    if not plot_datasets:
        print("No datasets have both single-step and ours values. Skip plotting.")
        return

    # 1 行多列
    fig_w = max(10, 3.0 * len(plot_datasets))
    fig, axes = plt.subplots(1, len(plot_datasets), figsize=(fig_w, 3.8), sharey=True)
    if len(plot_datasets) == 1:
        axes = [axes]

    for ax, ds_name in zip(axes, plot_datasets):
        data = [
            single_vals_by_ds[ds_name],
            ours_vals_by_ds[ds_name],
        ]
        ax.boxplot(
            data,
            widths=0.6,
            showfliers=False,
        )
        ax.set_xticklabels(["Single-step", "Ours"], rotation=15)
        ax.set_title(ds_name)
        ax.set_ylim(0.0, 1.05)

    axes[0].set_ylabel("Answer Consistency (within last K steps)")
    plt.tight_layout()
    out_path = "consistency_boxplot_ds_llama8b.png"
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    main()
