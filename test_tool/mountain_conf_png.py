import argparse
import json
from pathlib import Path
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib.lines import Line2D

# -------------------------
# Defaults
# -------------------------
K_TO_PLOT = [4, 5, 6]
ALPHA_TO_PLOT = 0.7

# 你要画的 6 个数据集（folder_name, display_name）
# 如果你的目录名不长这样，直接改 folder_name 为真实目录名即可
DEFAULT_DATASETS = [
    ("olympiadbench_maths_en", "OlympiadBench"),
    ("aime24", "AIME24"),
    ("aime25", "AIME25"),
    ("amc", "AMC23"),
    ("gpqa", "GPQA-D"),
    ("math", "MATH500"),
]


def parse_is_true(entry: dict) -> bool:
    if not isinstance(entry, dict):
        return False
    if entry.get("is_equal") is True:
        return True
    llm = entry.get("llm_judge_equal")
    if isinstance(llm, list) and len(llm) > 0:
        return str(llm[0]).strip().lower() == "true"
    return False


def get_answer(entry: dict):
    for key in ["prestep_answer", "answer", "final_answer", "pred_answer"]:
        v = entry.get(key, None)
        if v is None:
            continue
        if isinstance(v, list) and len(v) > 0:
            v = v[0]
        if isinstance(v, str):
            v = v.strip()
            return v if v else None
        return str(v)
    return None


def get_conf(entry: dict, conf_key: str):
    c = entry.get(conf_key, None)
    if c is None:
        return None
    if isinstance(c, list) and len(c) > 0:
        c = c[0]
    try:
        return float(c)
    except Exception:
        return None


def load_jsonl(path: Path):
    """Normalize each line to list[list[dict]] -> return list of groups (list[dict])."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, list):
                if len(obj) > 0 and isinstance(obj[0], list):
                    data.extend(obj)
                else:
                    data.append(obj)
    return data


def collect_trace_scores_no_threshold(group, conf_key: str, k: int, alpha: float):
    """
    Return (correct_scores, incorrect_scores) for this group, step-level, no thresholding.
    S_t(k,alpha) = max_a [ alpha*freq(a) + (1-alpha)*avg_conf(a) ] within the window.
    """
    T = len(group)
    answers = [get_answer(e) for e in group]
    confs = [(get_conf(e, conf_key) or 0.0) for e in group]
    labels = [parse_is_true(e) for e in group]

    correct_scores, incorrect_scores = [], []

    for t in range(T):
        if t + 1 < k:
            continue
        window_ans = answers[t - k + 1 : t + 1]
        window_conf = confs[t - k + 1 : t + 1]

        stats = {}
        for ans, conf in zip(window_ans, window_conf):
            if ans is None:
                continue
            if ans not in stats:
                stats[ans] = {"cnt": 0, "conf_sum": 0.0}
            stats[ans]["cnt"] += 1
            stats[ans]["conf_sum"] += conf

        if not stats:
            continue

        best = None
        for ans, st in stats.items():
            freq = st["cnt"] / k
            avg_conf = st["conf_sum"] / st["cnt"]
            s = alpha * freq + (1.0 - alpha) * avg_conf
            if best is None or s > best:
                best = s

        if best is None:
            continue

        if labels[t]:
            correct_scores.append(best)
        else:
            incorrect_scores.append(best)

    return correct_scores, incorrect_scores


def plot_ridgeline_kde(
    scores_by_ds,
    out_dir,
    filename_prefix,
    bw_method="scott",
    xlim=(0.2, 1.0),
    n_grid=400,
    ridge_height=0.75,   # 每行山峦最大高度
    ridge_gap=1.05,      # 行间距（越大越不容易重叠）
):
    """
    Ridgeline (joyplot) with Correct + Incorrect per dataset (same row).
    scores_by_ds: list of tuples [(display_name, correct_list, incorrect_list), ...] in desired order
    """
    os.makedirs(out_dir, exist_ok=True)
    out_dir = Path(out_dir)

    # x grid
    x_vals = np.linspace(xlim[0], xlim[1], n_grid)

    # prepare colors: one color per dataset (default matplotlib cycle)
    prop_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not prop_cycle:
        prop_cycle = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]

    # style
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 11,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 11,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    n = len(scores_by_ds)
    if n == 0:
        print("[Warn] No datasets to plot.")
        return

    # figure height scales with number of ridges
    fig_h = max(3.2, 0.55 * n + 1.2)
    fig, ax = plt.subplots(figsize=(7.0, fig_h), dpi=220)

    # draw from top to bottom
    for i, (ds_name, correct_conf, incorrect_conf) in enumerate(scores_by_ds):
        y0 = (n - 1 - i) * ridge_gap
        color = prop_cycle[i % len(prop_cycle)]

        correct_conf = np.asarray(correct_conf, dtype=float)
        incorrect_conf = np.asarray(incorrect_conf, dtype=float)

        # if not enough points, skip KDE but still show label
        has_c = len(correct_conf) >= 2
        has_w = len(incorrect_conf) >= 2

        y_c = None
        y_w = None

        if has_c:
            kde_c = gaussian_kde(correct_conf, bw_method=bw_method)
            y_c = kde_c(x_vals)
        if has_w:
            kde_w = gaussian_kde(incorrect_conf, bw_method=bw_method)
            y_w = kde_w(x_vals)

        # normalize within dataset (so heights comparable by shape, not sample count)
        peak = 0.0
        if y_c is not None:
            peak = max(peak, float(np.max(y_c)))
        if y_w is not None:
            peak = max(peak, float(np.max(y_w)))
        if peak <= 0:
            peak = 1.0

        if y_c is not None:
            yc = (y_c / peak) * ridge_height
            ax.plot(x_vals, y0 + yc, linewidth=1.8, linestyle="-", color=color)
            ax.fill_between(x_vals, y0, y0 + yc, alpha=0.18, color=color, linewidth=0)

        if y_w is not None:
            yw = (y_w / peak) * ridge_height
            ax.plot(x_vals, y0 + yw, linewidth=1.8, linestyle="--", color=color)
            ax.fill_between(x_vals, y0, y0 + yw, alpha=0.10, color=color, linewidth=0)

        # dataset label (left)
        ax.text(
            xlim[0] - 0.01 * (xlim[1] - xlim[0]),
            y0 + ridge_height * 0.55,
            ds_name,
            ha="right",
            va="center",
            fontsize=11,
        )

        # baseline
        ax.hlines(y0, xlim[0], xlim[1], color="black", linewidth=0.6, alpha=0.35)

    # axis
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.35, (n - 1) * ridge_gap + ridge_height + 0.35)
    ax.set_xlabel("TRACE Stability Score")

    # hide y axis completely
    ax.set_yticks([])
    ax.set_ylabel(None)

    # clean look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(False)

    # legend: show only line styles (not per-dataset colors)
    legend_elems = [
        Line2D([0], [0], color="black", lw=2.0, linestyle="-", label="Correct"),
        Line2D([0], [0], color="black", lw=2.0, linestyle="--", label="Incorrect"),
    ]
    ax.legend(handles=legend_elems, frameon=False, loc="upper right")

    fig.tight_layout()

    pdf_path = out_dir / f"{filename_prefix}.pdf"
    png_path = out_dir / f"{filename_prefix}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    print(f"[Saved] {pdf_path}")
    print(f"[Saved] {png_path}")


def parse_dataset_list(arg: str):
    """
    Optional: --data_names "folder1:Display1,folder2:Display2,..."
    If no ':', folder==display.
    """
    items = []
    for part in arg.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            folder, disp = part.split(":", 1)
            items.append((folder.strip(), disp.strip()))
        else:
            items.append((part, part))
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen3-8b")
    parser.add_argument("--base_dir", type=str, default="/home/lijiakun25/math-inference/llm_output")
    parser.add_argument("--conf_key", type=str, default="my_confidence")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--bw", type=str, default="scott", choices=["scott", "silverman"])
    parser.add_argument("--k", type=int, default=5, help="k used in TRACE stability score (ridgeline)")
    parser.add_argument("--alpha", type=float, default=ALPHA_TO_PLOT)
    parser.add_argument(
        "--data_names",
        type=str,
        default="",
        help='Optional override. Example: "olympiadbench_maths_en:OlympiadBench,aime24:AIME24,..."',
    )
    args = parser.parse_args()

    datasets = parse_dataset_list(args.data_names) if args.data_names else DEFAULT_DATASETS

    # output dir
    out_dir = Path(args.out_dir) if args.out_dir else (Path(args.base_dir) / "trace_score_ridgeline")
    out_dir.mkdir(parents=True, exist_ok=True)

    scores_by_ds = []
    for folder_name, display_name in datasets:
        jsonl_path = Path(args.base_dir) / folder_name / args.model_name / "split_steps.jsonl"
        if not jsonl_path.exists():
            print(f"[Warn] missing: {jsonl_path}  (skip {display_name})")
            continue

        log_entries = load_jsonl(jsonl_path)

        all_correct, all_incorrect = [], []
        for group in log_entries:
            if not isinstance(group, list):
                continue
            c, w = collect_trace_scores_no_threshold(
                group,
                conf_key=args.conf_key,
                k=args.k,
                alpha=args.alpha,
            )
            all_correct.extend(c)
            all_incorrect.extend(w)

        print(f"[Info] {display_name}: correct={len(all_correct)}, incorrect={len(all_incorrect)}")
        scores_by_ds.append((display_name, all_correct, all_incorrect))

    # plot
    filename_prefix = f"trace_ridgeline_k{args.k}_a{args.alpha}"
    plot_ridgeline_kde(
        scores_by_ds=scores_by_ds,
        out_dir=out_dir,
        filename_prefix=filename_prefix,
        bw_method=args.bw,
        xlim=(0.2, 1.0),
    )


if __name__ == "__main__":
    main()
