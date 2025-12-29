import os
import sys
import json
import re
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ===== FIX IMPORT PATH (so `from utils...` works when running from test_tool/) =====
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
# =================================================================================

from utils.grader import math_equal  # noqa

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
MIN_STEPS = 3
STOP_INDEX_IS_ONE_BASED = False

# 你指定的配置（不包含 AIME24）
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
    "aime24": {  # <- 如果你确实要删 aime24，就把这一段整个删掉；你刚刚说“不用 aime24”
        "single": {"thr": 0.80, "K": 6},
        "ours":   {"k": 6, "alpha": 0.7, "thr": 0.70},
    },
}

# 如果你明确不要 aime24，直接在这里排除（更保险）
EXCLUDE_DATASETS = {"aime24"}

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
    for ds_name in os.listdir(base_dir):
        if ds_name in EXCLUDE_DATASETS:
            continue
        if ds_name not in CONFIG:
            continue
        ds_path = os.path.join(base_dir, ds_name)
        if not os.path.isdir(ds_path):
            continue

        for model_name in os.listdir(ds_path):
            if "nothinking" in model_name and "gemini" not in model_name:
                continue
            if "gemini" not in model_name:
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


def consistency_against_exit(group, stop_idx, K):
    """fraction of last-K steps whose answers equal the exit-step answer (math_equal)."""
    if stop_idx is None or stop_idx < 0 or stop_idx >= len(group):
        return None

    a_exit = get_answer(group[stop_idx])
    if a_exit is None:
        return None

    start = max(0, stop_idx - K + 1)
    window = group[start: stop_idx + 1]
    if not window:
        return None

    same, total = 0, 0
    for st in window:
        a = get_answer(st)
        if a is None:
            continue
        total += 1
        try:
            if math_equal(a, a_exit):
                same += 1
        except Exception:
            pass

    if total == 0:
        return None
    return same / total


def main():
    single_all = []
    ours_all = []

    per_ds_counts = defaultdict(lambda: {"single": 0, "ours": 0, "kept": 0, "skipped_short": 0})

    file_idx = 0
    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        file_idx += 1
        print(f"[{file_idx:04d}] reading {ds_name} | {model_name}")

        s_thr = float(CONFIG[ds_name]["single"]["thr"])
        s_K = int(CONFIG[ds_name]["single"]["K"])

        o_thr = float(CONFIG[ds_name]["ours"]["thr"])
        o_k = int(CONFIG[ds_name]["ours"]["k"])
        o_alpha = float(CONFIG[ds_name]["ours"]["alpha"])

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
                        per_ds_counts[ds_name]["skipped_short"] += 1
                        continue
                    per_ds_counts[ds_name]["kept"] += 1

                    last = group[-1]
                    if not isinstance(last, dict):
                        continue
                    es = last.get("early_stop_dict", None)
                    if not isinstance(es, dict) or not es:
                        continue

                    best_single_stop = None
                    best_ours_stop = None

                    for key, raw_idx in es.items():
                        stop_idx = safe_stop_idx(raw_idx)
                        if stop_idx is None or stop_idx >= len(group):
                            continue

                        m = PAT_SINGLE.match(key)
                        if m:
                            thr = float(m.group(1))
                            if abs(thr - s_thr) < 1e-9:
                                if best_single_stop is None or stop_idx < best_single_stop:
                                    best_single_stop = stop_idx
                            continue

                        m = PAT_OURS.match(key)
                        if m:
                            thr = float(m.group(1))
                            k = int(m.group(2))
                            alpha = float(m.group(3))
                            if (abs(thr - o_thr) < 1e-9 and k == o_k and abs(alpha - o_alpha) < 1e-9):
                                if best_ours_stop is None or stop_idx < best_ours_stop:
                                    best_ours_stop = stop_idx
                            continue

                    if best_single_stop is not None:
                        c = consistency_against_exit(group, best_single_stop, s_K)
                        if c is not None:
                            single_all.append(c)
                            per_ds_counts[ds_name]["single"] += 1

                    if best_ours_stop is not None:
                        c = consistency_against_exit(group, best_ours_stop, o_k)
                        if c is not None:
                            ours_all.append(c)
                            per_ds_counts[ds_name]["ours"] += 1

    # ----- print summary -----
    print("\n==================== Summary (merged across datasets) ====================")
    print(f"Single-step n={len(single_all)} | Ours n={len(ours_all)}")
    for ds in sorted(per_ds_counts.keys()):
        d = per_ds_counts[ds]
        print(f"  {ds}: kept={d['kept']}, single_n={d['single']}, ours_n={d['ours']}, skipped_short={d['skipped_short']}")

    if len(single_all) == 0 or len(ours_all) == 0:
        print("Not enough data to plot (one side is empty).")
        return


    # ----- plot: prettier boxplot (box + jitter + mean markers) -----
    data = [np.array(single_all, dtype=float), np.array(ours_all, dtype=float)]
    labels = ["Single-Step", "TRACE"]

    # ✅ colors you specified
    c_single = "#77A7BB"
    c_trace  = "#E9AE38"
    colors = [c_single, c_trace]

    def darken(hex_color, factor=0.75):
        """factor < 1 -> darker"""
        rgb = np.array(mcolors.to_rgb(hex_color))
        return mcolors.to_hex(rgb * factor)

    fig, ax = plt.subplots(figsize=(3.3, 2.5), dpi=300)

    bp = ax.boxplot(
        data,
        labels=labels,
        widths=0.55,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.2),
        whiskerprops=dict(color="#444444", linewidth=1.1),
        capprops=dict(color="#444444", linewidth=1.1),
        boxprops=dict(edgecolor="#444444", linewidth=1.1),
    )

    # ✅ fill box colors
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)

    # ✅ jitter points (nicer): smaller + better alpha + subtle outline
    rng = np.random.default_rng(0)
    for i, (vals, c) in enumerate(zip(data, colors), start=1):
        x = rng.normal(loc=i, scale=0.06, size=len(vals))
        ax.scatter(
            x, vals,
            s=10,                 # a bit larger but cleaner
            alpha=0.28,
            c=darken(c, 0.7),     # slightly darker than box
            edgecolors="white",   # white outline looks crisp on print
            linewidths=0.35,
            zorder=2
        )

    # ✅ mean markers: white-filled diamond with black edge
    means = [float(np.mean(v)) for v in data]
    ax.scatter(
        [1, 2], means,
        s=46,
        marker="D",
        facecolors="white",
        edgecolors="black",
        linewidths=1.0,
        zorder=3,
        label="Mean"
    )

    # limits / labels
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Answer Consistency", fontsize=16)
    ax.tick_params(axis="both", labelsize=12)

    # ✅ grid nicer
    ax.grid(True, axis="y", linewidth=0.6, alpha=0.25)
    ax.set_axisbelow(True)

    # ✅ remove top/right spines (clean look)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ✅ legend (compact)
    ax.legend(
        frameon=True,
        loc="lower right",
        fontsize=10,
        handlelength=1.1,
        borderpad=0.25,
        labelspacing=0.25,
    )

    plt.tight_layout(pad=0.2)
    out_path = "consistency_boxplot_all_ds.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close()
    print(f"\nSaved figure: {out_path}")


if __name__ == "__main__":
    main()
