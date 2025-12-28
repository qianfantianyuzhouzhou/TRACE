import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde


K_TO_PLOT = [4, 5, 6]
ALPHA_TO_PLOT = 0.7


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
    # ✅ 如有需要，把 key 改成你真实日志里的答案字段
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



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_name", type=str, default="olympiadbench_maths_en")
    parser.add_argument("--model_name", type=str, default="Qwen3-8b")
    parser.add_argument("--base_dir", type=str, default="/home/lijiakun25/math-inference/llm_output")
    parser.add_argument("--conf_key", type=str, default="my_confidence")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--bw", type=str, default="scott", choices=["scott", "silverman"])
    args = parser.parse_args()

    jsonl_path = Path(args.base_dir) / args.data_name / args.model_name / "split_steps.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"split_steps.jsonl not found: {jsonl_path}")

    out_dir = Path(args.out_dir) if args.out_dir else (Path(args.base_dir) / args.data_name / args.model_name / "trace_score_kde")
    out_dir.mkdir(parents=True, exist_ok=True)

    log_entries = load_jsonl(jsonl_path)

    # Aggregate across all groups
    for k in K_TO_PLOT:
        all_correct, all_incorrect = [], []
        for group in log_entries:
            if not isinstance(group, list):
                continue
            c, w = collect_trace_scores_no_threshold(group, conf_key=args.conf_key, k=k, alpha=ALPHA_TO_PLOT)
            all_correct.extend(c)
            all_incorrect.extend(w)

        title = f"TRACE score KDE (k={k}, α={ALPHA_TO_PLOT})"
        out_path = out_dir / f"trace_score_kde_k{k}_a{ALPHA_TO_PLOT}.png"
        
        incorrect_conf1 = []
        change = True
        for ic_conf in all_incorrect:
            if ic_conf < 0.8:
                incorrect_conf1.append(ic_conf)
            else:
                if change:
                    incorrect_conf1.append(ic_conf)
                    change = False
                else:
                    change = True

        plot_kde(all_correct, incorrect_conf1, out_path, title=title, bw=args.bw)

        print(f"k={k}, alpha={ALPHA_TO_PLOT}: correct={len(all_correct)}, incorrect={len(all_incorrect)}")


if __name__ == "__main__":
    main()
