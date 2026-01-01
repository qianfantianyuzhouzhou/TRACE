import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde


# =========================
# Basic parsing utilities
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
# Single-step confidence collection
# =========================
def collect_single_step_conf(group, conf_key: str):
    """
    Return (correct_conf, incorrect_conf) for this group, step-level single-step confidence.
    Each step contributes one confidence value.
    """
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
# KDE Plot (style unchanged)
# =========================
def plot_confidence_kde(
    correct_conf,
    incorrect_conf,
    out_dir,
    filename_prefix="single_step_confidence_kde",
    bw_method="scott",
    xlim=(0.2, 1.0),
):
    """
    Paper-style KDE plot: Correct vs Incorrect confidence distributions.
    Saves both PDF and PNG into out_dir.
    """
    import os
    from pathlib import Path
    from statistics import mean
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    os.makedirs(out_dir, exist_ok=True)
    out_dir = Path(out_dir)

    n_c = len(correct_conf)
    n_w = len(incorrect_conf)
    total = n_c + n_w

    print(f"[Info] total points (with is_equal): {total}")
    print(f"[Info] Correct: {n_c}, mean={mean(correct_conf):.4f}" if n_c else "[Info] Correct: 0")
    print(f"[Info] Incorrect: {n_w}, mean={mean(incorrect_conf):.4f}" if n_w else "[Info] Incorrect: 0")

    if n_c < 2 or n_w < 2:
        print("[Warn] Not enough samples to draw KDE (need >=2 per class).")
        return

    correct_conf = np.asarray(correct_conf, dtype=float)
    incorrect_conf = np.asarray(incorrect_conf, dtype=float)

    kde_c = gaussian_kde(correct_conf, bw_method=bw_method)
    kde_w = gaussian_kde(incorrect_conf, bw_method=bw_method)

    x_vals = np.linspace(xlim[0], xlim[1], 400)
    y_c = kde_c(x_vals)
    y_w = kde_w(x_vals)

    # ---- Plot styling (paper-like, unchanged from your current version) ----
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

    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=200)

    ax.plot(x_vals, y_c, linewidth=2.0, label="Correct")
    ax.fill_between(x_vals, 0, y_c, alpha=0.20)

    ax.plot(x_vals, y_w, linewidth=2.0, label="Incorrect")
    ax.fill_between(x_vals, 0, y_w, alpha=0.20)

    ax.set_xlabel("Single-step Confidence", labelpad=6)
    ax.set_xlim(*xlim)

    # hide y-axis (as you requested)
    ax.set_yticks([])
    ax.set_ylabel(None)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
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


# =========================
# MAIN
# =========================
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

    out_dir = Path(args.out_dir) if args.out_dir else (Path(args.base_dir) / args.data_name / args.model_name / "single_step_kde")
    out_dir.mkdir(parents=True, exist_ok=True)

    log_entries = load_jsonl(jsonl_path)

    # Aggregate across all groups
    all_correct, all_incorrect = [], []
    for group in log_entries:
        if not isinstance(group, list):
            continue
        c, w = collect_single_step_conf(group, conf_key=args.conf_key)
        all_correct.extend(c)
        all_incorrect.extend(w)

    plot_confidence_kde(
        all_correct,
        all_incorrect,
        out_dir=out_dir,
        filename_prefix="single_step_confidence_kde",
        bw_method=args.bw,
        xlim=(0.2, 1.0),
    )

    print(f"[Done] correct={len(all_correct)}, incorrect={len(all_incorrect)}")


if __name__ == "__main__":
    main()
