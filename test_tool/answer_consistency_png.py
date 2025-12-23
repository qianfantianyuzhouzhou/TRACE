# test_tool/answer_consistency_ecdf.py
# ECDF/CDF plots for answer consistency at early-exit points
# - DS-llama-8b (model filter: name contains "lama", excludes "nothinking")
# - Dataset-specific parameter configs (single-step vs ours)
# - Skips datasets not listed in CONFIG (e.g., GPQA), and explicitly excludes AIME24 here
# Output: consistency_ecdf_ds_llama8b.png (saved to current working directory)

import os
import sys
import json
import re
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

# ===== FIX IMPORT PATH (so `from utils...` works when running from test_tool/) =====
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
# =================================================================================

from utils.grader import math_equal  # noqa

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
MIN_STEPS = 3

# If early_stop_dict stores 1-based step indices, set True
STOP_INDEX_IS_ONE_BASED = False

# -----------------------
# Dataset-specific configs (EXCLUDING aime24 per your request)
# Keys must match dataset directory names under BASE_DIR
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
    Iterate dataset/model files:
      - only datasets in CONFIG
      - model_name contains "lama"
      - excludes "nothinking"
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
    Consistency@K: in window [max(0, stop_idx-K+1), stop_idx],
    fraction whose induced answer matches exit-step answer (via math_equal).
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

    same, total = 0, 0
    for st in window:
        a = get_answer(st)
        if a is None:
            continue
        total += 1
        try:
            if math_equal(a, a_stop):
                same += 1
        except Exception:
            # if math_equal throws on some formatting, treat as non-match
            pass

    if total == 0:
        return None
    return same / total


def ecdf(vals):
    """Return x,y for ECDF."""
    x = np.sort(np.asarray(vals, dtype=float))
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


def dataset_short_name(ds):
    mapping = {
        "olympiadbench_maths_en": "OlympiadBench",
        "math": "MATH",
        "amc": "AMC23",
        "aime25": "AIME25",
    }
    return mapping.get(ds, ds)


def main():
    # raw consistency values
    single_vals_by_ds = defaultdict(list)
    ours_vals_by_ds = defaultdict(list)

    # some meta
    meta = defaultdict(lambda: {"kept": 0, "skipped_short": 0, "single_n": 0, "ours_n": 0})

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
                        meta[ds_name]["skipped_short"] += 1
                        continue
                    meta[ds_name]["kept"] += 1

                    last = group[-1]
                    if not isinstance(last, dict):
                        continue
                    es = last.get("early_stop_dict", None)
                    if not isinstance(es, dict) or not es:
                        continue

                    # per-question: take earliest stop for each rule (more conservative/consistent)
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
                            if (abs(thr - o_thr) < 1e-9 and
                                k == o_k and
                                abs(alpha - o_alpha) < 1e-9):
                                if best_ours_stop is None or stop_idx < best_ours_stop:
                                    best_ours_stop = stop_idx
                            continue

                    if best_single_stop is not None:
                        c = answer_consistency_against_stop(group, best_single_stop, s_K)
                        if c is not None:
                            single_vals_by_ds[ds_name].append(c)
                            meta[ds_name]["single_n"] += 1

                    if best_ours_stop is not None:
                        c = answer_consistency_against_stop(group, best_ours_stop, o_k)
                        if c is not None:
                            ours_vals_by_ds[ds_name].append(c)
                            meta[ds_name]["ours_n"] += 1

    # ---- print quick summary ----
    print("\n==================== ECDF data summary ====================\n")
    for ds in CONFIG.keys():
        print(f"[{ds}] kept={meta[ds]['kept']} skipped_short={meta[ds]['skipped_short']} "
              f"| single_n={meta[ds]['single_n']} ours_n={meta[ds]['ours_n']}")

    # ---- plotting ----
    # only plot datasets where both methods have values
    plot_datasets = [ds for ds in CONFIG.keys()
                     if len(single_vals_by_ds[ds]) > 0 and len(ours_vals_by_ds[ds]) > 0]

    if not plot_datasets:
        print("No datasets have both single-step and ours values. Skip plotting.")
        return

    # layout: 2 columns for readability
    n = len(plot_datasets)
    ncols = 2 if n >= 2 else 1
    nrows = int(np.ceil(n / ncols))

    fig_w = 6.8 * ncols
    fig_h = 2.8 * nrows
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), sharex=True, sharey=True)
    axes = np.array(axes).reshape(-1)

    for i, ds in enumerate(plot_datasets):
        ax = axes[i]

        x1, y1 = ecdf(single_vals_by_ds[ds])
        x2, y2 = ecdf(ours_vals_by_ds[ds])

        ax.step(x1, y1, where="post", label="Single-step")
        ax.step(x2, y2, where="post", label="Ours (ACS+CTS)")

        ax.set_title(dataset_short_name(ds))
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, linewidth=0.5, alpha=0.4)

        # show legend only in first subplot to reduce clutter
        if i == 0:
            ax.legend(frameon=True)

    # turn off unused axes
    for j in range(len(plot_datasets), len(axes)):
        axes[j].axis("off")

    fig.text(0.5, 0.02, "Answer Consistency (within last K steps)", ha="center")
    fig.text(0.02, 0.5, "ECDF: P(consistency ≤ x)", va="center", rotation="vertical")

    plt.tight_layout(rect=[0.04, 0.05, 1.0, 1.0])
    out_path = "consistency_ecdf_ds_llama8b.png"
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"\nSaved figure: {out_path}")


if __name__ == "__main__":
    main()
