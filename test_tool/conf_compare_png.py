import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# =========================
# Config
# =========================
K_TO_PLOT = [4]          # 你如果只要一个 k，就用 [4]
ALPHA_TO_PLOT = 0.7

DATASETS = ["olympiadbench_maths_en", "math"]   # ✅ 两个数据集
DATASET_TITLE = {
    "olympiadbench_maths_en": "OlympiadBench",
    "math": "MATH",
}

# =========================
# Utils
# =========================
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

# =========================
# TRACE score
# =========================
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

# =========================
# Single-step confidence
# =========================
def collect_single_step_conf(group, conf_key: str):
    correct_conf, incorrect_conf = [], []
    for e in group:
        if not isinstance(e, dict):
            continue
        c = get_conf(e, conf_key)
        if c is None:
            continue
        if parse_is_true(e):
            correct_conf.append(c)
        else:
            incorrect_conf.append(c)
    return correct_conf, incorrect_conf

# =========================
# Plot helper: draw KDE on one axis (style same as your version)
# =========================
def subsample_to_match(correct_ss, incorrect_ss, correct_trace, incorrect_trace, seed=42):
    """
    Subsample (correct_ss, incorrect_ss) to match total size of (correct_trace, incorrect_trace),
    keeping the correct/incorrect ratio in ss.
    """
    rng = np.random.default_rng(seed)

    n_target = len(correct_trace) + len(incorrect_trace)
    n_total = len(correct_ss) + len(incorrect_ss)

    # if ss already smaller or equal, do nothing
    if n_total <= n_target or n_target <= 0:
        return correct_ss, incorrect_ss

    # keep class proportion
    p = len(correct_ss) / n_total if n_total > 0 else 0.5
    n_c = int(round(n_target * p))
    n_w = n_target - n_c

    correct_ss = np.asarray(correct_ss)
    incorrect_ss = np.asarray(incorrect_ss)

    if len(correct_ss) > n_c:
        correct_ss = rng.choice(correct_ss, size=n_c, replace=False)
    if len(incorrect_ss) > n_w:
        incorrect_ss = rng.choice(incorrect_ss, size=n_w, replace=False)

    return list(correct_ss), list(incorrect_ss)


def draw_kde_on_ax(ax, correct_conf, incorrect_conf, bw_method="scott", xlim=(0.2, 1.0), xlabel=""):
    if len(correct_conf) < 2 or len(incorrect_conf) < 2:
        ax.text(0.5, 0.5, "Not enough samples", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlim(*xlim)
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.grid(False)
        ax.set_xlabel(xlabel, labelpad=6)
        return None, None

    correct_conf = np.asarray(correct_conf, dtype=float)
    incorrect_conf = np.asarray(incorrect_conf, dtype=float)

    kde_c = gaussian_kde(correct_conf, bw_method=bw_method)
    kde_w = gaussian_kde(incorrect_conf, bw_method=bw_method)

    x_vals = np.linspace(xlim[0], xlim[1], 400)
    y_c = kde_c(x_vals)
    y_w = kde_w(x_vals)

    h1 = ax.plot(x_vals, y_c, linewidth=2.0, label="Correct")[0]
    ax.fill_between(x_vals, 0, y_c, alpha=0.20)

    h2 = ax.plot(x_vals, y_w, linewidth=2.0, label="Incorrect")[0]
    ax.fill_between(x_vals, 0, y_w, alpha=0.20)

    ax.set_xlabel(xlabel, labelpad=6)
    ax.set_xlim(*xlim)

    ax.set_yticks([])
    ax.set_ylabel(None)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(False)

    return h1, h2


# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen3-8b")
    parser.add_argument("--base_dir", type=str, default="/home/lijiakun25/math-inference/llm_output")
    parser.add_argument("--conf_key", type=str, default="my_confidence")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--bw", type=str, default="scott", choices=["scott", "silverman"])
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    k = args.k

    # ---- output dir ----
    out_dir = Path(args.out_dir) if args.out_dir else (Path(args.base_dir) / "trace_vs_single_2ds")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- style (unchanged) ----
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 11,
        "axes.labelsize": 14,
        "legend.fontsize": 10,
        "xtick.labelsize": 12,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # ---- create figure: 4 rows x 1 col ----
    fig, axes = plt.subplots(4, 1, figsize=(5.2, 11.8), dpi=200)
    axes = axes.flatten()

    legend_handles = None
    legend_labels = ["Correct", "Incorrect"]

    row = 0
    for ds in DATASETS:
        jsonl_path = Path(args.base_dir) / ds / args.model_name / "split_steps.jsonl"
        if not jsonl_path.exists():
            raise FileNotFoundError(f"split_steps.jsonl not found: {jsonl_path}")

        groups = load_jsonl(jsonl_path)

        # (1) TRACE row
        all_c_trace, all_w_trace = [], []
        for g in groups:
            if not isinstance(g, list):
                continue
            c, w = collect_trace_scores_no_threshold(g, conf_key=args.conf_key, k=k, alpha=ALPHA_TO_PLOT)
            all_c_trace.extend(c)
            all_w_trace.extend(w)

        title_ds = DATASET_TITLE.get(ds, ds)
        xlabel_trace = f"TRACE Stability Score ({title_ds}, k={k}, α={ALPHA_TO_PLOT})"
        h1, h2 = draw_kde_on_ax(
            axes[row], all_c_trace, all_w_trace,
            bw_method=args.bw,
            xlim=(0.2, 1.0),
            xlabel=xlabel_trace
        )
        if legend_handles is None and h1 is not None:
            legend_handles = [h1, h2]
        row += 1

        # (2) Single-step row
        all_c_ss, all_w_ss = [], []
        for g in groups:
            if not isinstance(g, list):
                continue
            c, w = collect_single_step_conf(g, conf_key=args.conf_key)
            all_c_ss.extend(c)
            all_w_ss.extend(w)

        # ✅ ADD: subsample single-step to match TRACE sample count
        all_c_ss, all_w_ss = subsample_to_match(
            all_c_ss, all_w_ss,
            all_c_trace, all_w_trace,
            seed=42
        )

        xlabel_ss = f"Single-step Confidence ({title_ds})"
        h1, h2 = draw_kde_on_ax(
            axes[row], all_c_ss, all_w_ss,
            bw_method=args.bw,
            xlim=(0.2, 1.0),
            xlabel=xlabel_ss
        )
        row += 1
        
        print(f"[{ds}] TRACE points: correct={len(all_c_trace)}, incorrect={len(all_w_trace)}")
        print(f"[{ds}] Single-step points: correct={len(all_c_ss)}, incorrect={len(all_w_ss)}")

    # ---- global legend (one for whole figure) ----
    if legend_handles is not None:
        fig.legend(
            legend_handles, legend_labels,
            loc="upper center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, 1.01)
        )

    fig.tight_layout(rect=[0, 0, 1, 0.985])

    out_png = out_dir / f"trace_vs_single_4rows_{args.model_name}_k{k}.png"
    out_pdf = out_dir / f"trace_vs_single_4rows_{args.model_name}_k{k}.pdf"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"[Saved] {out_png}")
    print(f"[Saved] {out_pdf}")


if __name__ == "__main__":
    main()
