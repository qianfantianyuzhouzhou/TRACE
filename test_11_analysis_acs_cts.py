import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde


# =========================
# Hyperparameter grids
# =========================
K_LIST = [4, 5, 6, 7, 8]
ALPHA_LIST = [0.3, 0.5, 0.7]
THRESHOLD_LIST = [
    round(0.7 + 0.025 * i, 3)
    for i in range(int((0.9 - 0.7) / 0.025) + 1)
]


# =========================
# Correctness parsing
# =========================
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


# =========================
# Answer / confidence accessors
# =========================
def get_answer(entry: dict):
    """
    Extract induced answer at a step.
    You may need to adapt this to your actual log schema.

    Common candidates:
      - entry["prestep_answer"] (string like "\\frac{8}{21}")
      - entry["answer"]
      - entry["final_answer"]
    """
    if not isinstance(entry, dict):
        return None

    for key in ["prestep_answer", "answer", "final_answer", "pred_answer"]:
        v = entry.get(key, None)
        if v is None:
            continue
        # some logs store as list
        if isinstance(v, list) and len(v) > 0:
            v = v[0]
        if isinstance(v, str):
            v = v.strip()
            return v if v else None
        return str(v)

    return None


def get_conf(entry: dict, conf_key: str):
    """
    Extract confidence for the induced answer at a step.
    """
    if not isinstance(entry, dict):
        return None
    c = entry.get(conf_key, None)
    if c is None:
        return None
    if isinstance(c, list) and len(c) > 0:
        c = c[0]
    try:
        return float(c)
    except Exception:
        return None


# =========================
# Multi-step aggregation: collect MANY step-level scores (not first-stop)
# =========================
def collect_multistep_scores_for_group(group, conf_key: str):
    """
    Traverse a single reasoning trace (group: list[dict]).
    For each step t and each (k, alpha), compute best stability score S(a*) in the window.
    For each threshold th, if S(a*) >= th, record one sample score.

    Returns:
      scores_by_param[(k, alpha, th)] = {
        "correct": [scores...],
        "incorrect": [scores...]
      }

    Note:
      - One group can contribute multiple scores per param (across steps).
      - Coverage for a param = len(correct)+len(incorrect).
    """
    T = len(group)
    answers = [get_answer(e) for e in group]
    confs = [(get_conf(e, conf_key) or 0.0) for e in group]
    is_true = [parse_is_true(e) for e in group]

    scores_by_param = {
        (k, alpha, th): {"correct": [], "incorrect": []}
        for k in K_LIST
        for alpha in ALPHA_LIST
        for th in THRESHOLD_LIST
    }

    for t in range(T):
        for k in K_LIST:
            if t + 1 < k:
                continue

            window_ans = answers[t - k + 1 : t + 1]
            window_conf = confs[t - k + 1 : t + 1]

            # stats[ans] = {"cnt": int, "conf_sum": float}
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

            # For each alpha: compute best score among candidate answers
            # score = alpha * freq + (1-alpha) * avg_conf
            # where freq = count/k, avg_conf = conf_sum/count
            best_score_by_alpha = {}
            for alpha in ALPHA_LIST:
                best_score = None
                for ans, st in stats.items():
                    freq = st["cnt"] / k
                    avg_conf = st["conf_sum"] / st["cnt"]
                    s = alpha * freq + (1.0 - alpha) * avg_conf
                    if best_score is None or s > best_score:
                        best_score = s
                best_score_by_alpha[alpha] = best_score

            # label of THIS step (step-level correctness)
            label_correct = is_true[t]

            # record for each (k, alpha, th) if best_score>=th
            for alpha in ALPHA_LIST:
                s_star = best_score_by_alpha[alpha]
                if s_star is None:
                    continue
                for th in THRESHOLD_LIST:
                    if s_star >= th:
                        key = (k, alpha, th)
                        if label_correct:
                            scores_by_param[key]["correct"].append(s_star)
                        else:
                            scores_by_param[key]["incorrect"].append(s_star)

    return scores_by_param


def merge_scores_dict(dst, src):
    """
    Merge src scores_by_param into dst.
    """
    for key, v in src.items():
        dst[key]["correct"].extend(v["correct"])
        dst[key]["incorrect"].extend(v["incorrect"])


def summarize_scores(scores_by_param):
    """
    For each param, compute:
      - coverage: total count
      - correct_mean
      - incorrect_mean
    Returns list of dict rows.
    """
    rows = []
    for (k, alpha, th), v in scores_by_param.items():
        c_list = v["correct"]
        w_list = v["incorrect"]
        cov = len(c_list) + len(w_list)
        c_mean = float(np.mean(c_list)) if len(c_list) > 0 else float("nan")
        w_mean = float(np.mean(w_list)) if len(w_list) > 0 else float("nan")
        rows.append({
            "k": k,
            "alpha": alpha,
            "th": th,
            "coverage": cov,
            "correct_mean": c_mean,
            "incorrect_mean": w_mean,
        })
    return rows


# =========================
# Single-step confidence extraction (existing)
# =========================
def extract_single_step_confidences(log_entries, conf_key="my_confidence"):
    correct_conf = []
    incorrect_conf = []

    for sample in log_entries:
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


# =========================
# Plot KDE
# =========================
def plot_confidence_kde(correct_conf, incorrect_conf, out_dir: Path, filename_prefix: str,
                        bw_method="scott", xlim=(0.0, 1.0), title=None):
    out_dir.mkdir(parents=True, exist_ok=True)

    xs = np.linspace(xlim[0], xlim[1], 400)

    plt.figure(figsize=(4.2, 3.0))
    if len(correct_conf) > 1:
        kde_c = gaussian_kde(correct_conf, bw_method=bw_method)
        plt.plot(xs, kde_c(xs), label="Correct")
    if len(incorrect_conf) > 1:
        kde_w = gaussian_kde(incorrect_conf, bw_method=bw_method)
        plt.plot(xs, kde_w(xs), label="Incorrect")

    plt.xlim(xlim[0], xlim[1])
    plt.xlabel("Score")
    plt.ylabel("Density")
    if title is not None:
        plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)

    path = out_dir / f"{filename_prefix}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"[Saved] {path}")


# =========================
# I/O
# =========================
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

            if isinstance(obj, list):
                if len(obj) > 0 and isinstance(obj[0], list):
                    data.extend(obj)
                else:
                    data.append(obj)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_name", type=str, default="olympiadbench_maths_en")
    parser.add_argument("--model_name", type=str, default="Qwen3-8b")
    parser.add_argument("--base_dir", type=str, default="/home/lijiakun25/math-inference/llm_output")
    parser.add_argument("--conf_key", type=str, default="my_confidence")
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    jsonl_path = Path(args.base_dir) / args.data_name / args.model_name / "split_steps.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"split_steps.jsonl not found: {jsonl_path}")

    if args.out_dir is None:
        out_dir = Path(args.base_dir) / args.data_name / args.model_name / "trace_stats"
    else:
        out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_entries = load_jsonl(jsonl_path)

    # initialize global accumulator
    aggregated = {
        (k, alpha, th): {
            "correct_scores": [],
            "incorrect_scores": []
        }
        for k in K_LIST
        for alpha in ALPHA_LIST
        for th in THRESHOLD_LIST
    }

    # collect step-level scores
    for group in log_entries:
        if not isinstance(group, list):
            continue
        group_scores = collect_multistep_scores_for_group(group, conf_key=args.conf_key)
        for key, v in group_scores.items():
            aggregated[key]["correct_scores"].extend(v["correct"])
            aggregated[key]["incorrect_scores"].extend(v["incorrect"])

    # summarize
    summary = []
    for (k, alpha, th), v in aggregated.items():
        c_scores = v["correct_scores"]
        w_scores = v["incorrect_scores"]

        summary.append({
            "k": k,
            "alpha": alpha,
            "threshold": th,
            "coverage": len(c_scores) + len(w_scores),
            "correct_count": len(c_scores),
            "incorrect_count": len(w_scores),
            "correct_mean_score": float(np.mean(c_scores)) if c_scores else None,
            "incorrect_mean_score": float(np.mean(w_scores)) if w_scores else None,
        })

    # sort for convenience: high coverage first
    summary.sort(key=lambda x: (x["coverage"], x["correct_count"]), reverse=True)

    out_path = out_dir / "trace_step_level_stats.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
