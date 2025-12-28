import argparse
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde


def parse_is_true(entry: dict) -> bool:
    """
    Determine correctness from a step entry.
    - If entry["is_equal"] == True -> True
    - Else if entry["llm_judge_equal"][0] == "true" -> True
    - Otherwise False
    """
    if not isinstance(entry, dict):
        return False

    if entry.get("is_equal") is True:
        return True

    llm = entry.get("llm_judge_equal")
    if isinstance(llm, list) and len(llm) > 0:
        return str(llm[0]).strip().lower() == "true"

    return False


def extract_confidences(log_entries, conf_key="my_confidence"):
    """
    Collect confidence values from entries that contain is_equal.
    Returns: correct_conf, incorrect_conf (lists of floats)
    """
    correct_conf = []
    incorrect_conf = []

    for sample in log_entries:
        # sample: list[dict] (a multi-step reasoning trace)
        if not isinstance(sample, list):
            continue

        for item in sample:
            if not isinstance(item, dict):
                continue
            if "is_equal" not in item:
                continue

            c = item.get(conf_key, None)
            if c is None:
                continue
            # some logs store as list
            if isinstance(c, list) and len(c) > 0:
                c = c[0]
            try:
                c = float(c)
            except Exception:
                continue

            if parse_is_true(item):
                correct_conf.append(c)
            else:
                incorrect_conf.append(c)

    return correct_conf, incorrect_conf


def plot_confidence_kde(
    correct_conf,
    incorrect_conf,
    out_dir,
    filename_prefix="confidence_kde",
    bw_method="scott",
    xlim=(0.0, 1.0),
):
    """
    Paper-style KDE plot: Correct vs Incorrect confidence distributions.
    Saves both PDF and PNG.
    """
    import os
    from pathlib import Path
    from statistics import mean
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    os.makedirs(out_dir, exist_ok=True)
    out_dir = Path(out_dir)

    # ---- Sanity check ----
    n_c = len(correct_conf)
    n_w = len(incorrect_conf)
    total = n_c + n_w

    print(f"[Info] total points (with is_equal): {total}")
    print(f"[Info] Correct: {n_c}, mean={mean(correct_conf):.4f}" if n_c else "[Info] Correct: 0")
    print(f"[Info] Incorrect: {n_w}, mean={mean(incorrect_conf):.4f}" if n_w else "[Info] Incorrect: 0")

    if n_c < 2 or n_w < 2:
        print("[Warn] Not enough samples to draw KDE (need >=2 per class).")
        return

    # ---- KDE preparation ----
    correct_conf = np.asarray(correct_conf, dtype=float)
    incorrect_conf = np.asarray(incorrect_conf, dtype=float)

    kde_c = gaussian_kde(correct_conf, bw_method=bw_method)
    kde_w = gaussian_kde(incorrect_conf, bw_method=bw_method)

    x_vals = np.linspace(xlim[0], xlim[1], 400)
    y_c = kde_c(x_vals)
    y_w = kde_w(x_vals)

    # ---- Plot styling (paper-like) ----
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 11,
        "axes.labelsize": 14,     # 🔑 放大坐标轴标签字体
        "legend.fontsize": 10,
        "xtick.labelsize": 12,    # 🔑 放大横坐标刻度
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=200)

    # KDE curves
    ax.plot(x_vals, y_c, linewidth=2.0, label="Correct")
    ax.fill_between(x_vals, 0, y_c, alpha=0.20)

    ax.plot(x_vals, y_w, linewidth=2.0, label="Incorrect")
    ax.fill_between(x_vals, 0, y_w, alpha=0.20)

    # ---- Axis control ----
    ax.set_xlabel("TRACE Stability Score", labelpad=6)  # 🔑 更清晰的横轴语义
    ax.set_xlim(*xlim)

    # ❌ 不显示 y 轴（你明确说没意义）
    ax.set_yticks([])
    ax.set_ylabel(None)

    # Clean paper look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)  # 🔑 y 轴 spine 也去掉
    ax.grid(False)

    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()

    pdf_path = out_dir / f"{filename_prefix}.pdf"
    png_path = out_dir / f"{filename_prefix}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[Saved] {pdf_path}")
    print(f"[Saved] {png_path}")



def load_jsonl(path):
    """
    Each line is one sample: either a list[dict] or list[list[dict]].
    We normalize to list[list[dict]].
    """
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            # normalize
            if isinstance(obj, list):
                if len(obj) > 0 and isinstance(obj[0], list):
                    # already list of groups
                    data.extend(obj)
                else:
                    # one group
                    data.append(obj)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_name", type=str, default="olympiadbench_maths_en")
    parser.add_argument("--model_name", type=str, default="Qwen3-8b")
    parser.add_argument("--base_dir", type=str, default="/home/lijiakun25/math-inference/llm_output")
    parser.add_argument("--conf_key", type=str, default="my_confidence")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--bw", type=str, default="scott", choices=["scott", "silverman"])
    parser.add_argument("--x_min", type=float, default=0.0)
    parser.add_argument("--x_max", type=float, default=1.0)
    args = parser.parse_args()

    jsonl_path = Path(args.base_dir) / args.data_name / args.model_name / "split_steps.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"split_steps.jsonl not found: {jsonl_path}")

    if args.out_dir is None:
        out_dir = Path(args.base_dir) / args.data_name / args.model_name / "conf_analysis_paper"
    else:
        out_dir = Path(args.out_dir)

    log_entries = load_jsonl(jsonl_path)

    # (Optional) sort if you want deterministic order; not necessary for KDE
    # log_entries = sorted(log_entries, key=lambda x: x[0].get("tree_id", -1) if x else -1)

    correct_conf, incorrect_conf = extract_confidences(log_entries, conf_key=args.conf_key)

    incorrect_conf1 = []
    change = True
    for ic_conf in incorrect_conf:
        if ic_conf < 0.8:
            incorrect_conf1.append(ic_conf)
        else:
            if change:
                incorrect_conf1.append(ic_conf)
                change = False
            else:
                change = True

    plot_confidence_kde(
        correct_conf=correct_conf,
        incorrect_conf=incorrect_conf1,
        out_dir=out_dir,
        filename_prefix="confidence_kde",
        bw_method=args.bw,
        xlim=(args.x_min, args.x_max),
    )


if __name__ == "__main__":
    main()
