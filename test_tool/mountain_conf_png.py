import argparse
import json
from pathlib import Path
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

# -------------------------
# Defaults
# -------------------------
ALPHA_TO_PLOT = 0.7

# 你现在要画的 5 个数据集（已去掉 GPQA）
# 改动：
# - OlympiadBench -> 分两行
# - MATH500 -> MATH
DEFAULT_DATASETS = [
    ("olympiadbench_maths_en", "Olympiad\nBench"),
    ("aime24", "AIME24"),
    ("aime25", "AIME25"),
    ("amc", "AMC23"),
    ("math", "MATH"),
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
        for _, st in stats.items():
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
    ridge_gap=1.05,      # ✅ 山脊间距更大（原来 0.78 太紧）
    ridge_height=0.90,   # 可保持或略降，避免“挤在一起显得间距小”
    title_text="Step-level TRACE stability score distributions (Correct vs. Incorrect)",
):
    """
    Ridgeline (joyplot) with Correct + Incorrect per dataset (same row).
    - 上下留白压缩
    - 标题更短
    - 图例横排（2列）
    """
    os.makedirs(out_dir, exist_ok=True)
    out_dir = Path(out_dir)

    x_vals = np.linspace(xlim[0], xlim[1], n_grid)

    prop_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not prop_cycle:
        prop_cycle = ["C0", "C1", "C2", "C3", "C4", "C5"]

    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    n = len(scores_by_ds)
    if n == 0:
        print("[Warn] No datasets to plot.")
        return

    # 你现在用于 figure* 右侧 0.3 宽：需要“高”，但别上下空太多
    # ✅ 更紧凑的高度：4行大概 2.4~2.8 inch（你截图这种 n=4 很合适）
    fig_h = max(3.2, 0.45 * n + 0.6) * 1.7
    fig, ax = plt.subplots(figsize=(7.0, fig_h), dpi=300)

    # 顶部内边距更小
    top_pad_rows = 0.15


    for i, (ds_name, correct_conf, incorrect_conf) in enumerate(scores_by_ds):
        y0 = (n - 1 - i) * ridge_gap + top_pad_rows
        color = prop_cycle[i % len(prop_cycle)]

        correct_conf = np.asarray(correct_conf, dtype=float)
        incorrect_conf = np.asarray(incorrect_conf, dtype=float)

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

        # dataset label
        ax.text(
            xlim[0] - 0.012 * (xlim[1] - xlim[0]),
            y0 + ridge_height * 0.55,
            ds_name,
            ha="right",
            va="center",
            fontsize=16
        )

        ax.hlines(y0, xlim[0], xlim[1], color="black", linewidth=0.6, alpha=0.30)

    # x axis
    ax.set_xlim(*xlim)
    ax.set_xlabel("TRACE Stability Score",fontsize=16)

    # x ticks: 0.2 step + bigger tick labels (只改 x tick 字号)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.tick_params(axis="x", labelsize=16)

    # hide y axis
    ax.set_yticks([])
    ax.set_ylabel(None)

    # clean spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(False)

    # y limits：紧贴内容，减少上下大空白
    y_min = -0.02
    y_max = top_pad_rows + (n - 1) * ridge_gap + ridge_height + 0.05
    ax.set_ylim(y_min, y_max)
    
    # title
    # fig.text(0.5, 0.992, title_text, ha="center", va="top")

    # legend: horizontal (2 columns)
    legend_elems = [
        Line2D([0], [0], color="black", lw=2.0, linestyle="-", label="Correct"),
        Line2D([0], [0], color="black", lw=2.0, linestyle="--", dash_capstyle="butt", label="Incorrect"),
    ]
    ax.legend(
        handles=legend_elems,
        frameon=False,
        loc="lower center",          # 注意这里用 lower center
        bbox_to_anchor=(0.5, 1.01),  # 图外一点点就好，别 1.05
        ncol=2,
        fontsize=12,
        columnspacing=1.0,
        handlelength=2.4,
        borderaxespad=0.0,
    )

    # tight layout：顶部留给标题+图例，但尽量少留
    fig.tight_layout(rect=[0.04, 0.12, 0.98, 0.98])

    pdf_path = out_dir / f"{filename_prefix}.pdf"
    png_path = out_dir / f"{filename_prefix}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.005)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.005)
    plt.close(fig)

    print(f"[Saved] {pdf_path}")
    print(f"[Saved] {png_path}")

def parse_dataset_list(arg: str):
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
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=ALPHA_TO_PLOT)
    parser.add_argument("--data_names", type=str, default="")
    args = parser.parse_args()

    datasets = parse_dataset_list(args.data_names) if args.data_names else DEFAULT_DATASETS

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

    filename_prefix = f"trace_ridgeline_k{args.k}_a{args.alpha}_tall"
    plot_ridgeline_kde(
        scores_by_ds=scores_by_ds,
        out_dir=out_dir,
        filename_prefix=filename_prefix,
        bw_method=args.bw,
        xlim=(0.2, 1.0),
    )


if __name__ == "__main__":
    main()
