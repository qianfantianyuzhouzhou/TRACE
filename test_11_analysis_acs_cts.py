import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np


# =========================
# Hyperparameter grids (no threshold)
# =========================
K_LIST = [4, 5, 6, 7, 8]
ALPHA_LIST = [0.3, 0.5, 0.7]


# =========================
# Correctness parsing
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


# =========================
# Answer / confidence accessors
# =========================
def get_answer(entry: dict):
    """
    Adapt keys to your log schema if needed.
    """
    if not isinstance(entry, dict):
        return None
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
# Collect TRACE per-step scores WITHOUT thresholding
# =========================
def collect_trace_scores_no_threshold(group, conf_key: str):
    """
    For each step t, for each (k, alpha), compute:
      - window stats over last k steps
      - best score among candidate answers in window:
          score = alpha * (count/k) + (1-alpha) * avg_conf
    Then store that best score as S_t(k, alpha) for this step t.

    Returns:
      scores_by_param[(k, alpha)] = {"correct": [...], "incorrect": [...]}
    """
    T = len(group)
    answers = [get_answer(e) for e in group]
    confs = [(get_conf(e, conf_key) or 0.0) for e in group]
    is_true = [parse_is_true(e) for e in group]

    scores_by_param = {
        (k, alpha): {"correct": [], "incorrect": []}
        for k in K_LIST
        for alpha in ALPHA_LIST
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

            label_correct = is_true[t]

            for alpha in ALPHA_LIST:
                best_score = None
                for ans, st in stats.items():
                    freq = st["cnt"] / k
                    avg_conf = st["conf_sum"] / st["cnt"]
                    s = alpha * freq + (1.0 - alpha) * avg_conf
                    if best_score is None or s > best_score:
                        best_score = s

                if best_score is None:
                    continue

                key = (k, alpha)
                if label_correct:
                    scores_by_param[key]["correct"].append(best_score)
                else:
                    scores_by_param[key]["incorrect"].append(best_score)

    return scores_by_param


def merge_scores(dst, src):
    for key, v in src.items():
        dst[key]["correct"].extend(v["correct"])
        dst[key]["incorrect"].extend(v["incorrect"])


def summarize(scores_by_param):
    rows = []
    for (k, alpha), v in scores_by_param.items():
        c = v["correct"]
        w = v["incorrect"]
        rows.append({
            "k": k,
            "alpha": alpha,
            "coverage": len(c) + len(w),
            "correct_count": len(c),
            "incorrect_count": len(w),
            "correct_mean_score": float(np.mean(c)) if len(c) > 0 else None,
            "incorrect_mean_score": float(np.mean(w)) if len(w) > 0 else None,
        })
    # sort: coverage desc, then gap desc
    rows.sort(
        key=lambda r: (
            r["coverage"],
            (r["correct_mean_score"] or -1) - (r["incorrect_mean_score"] or -1),
        ),
        reverse=True,
    )
    return rows


# =========================
# I/O
# =========================
def load_jsonl(path):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_name", type=str, default="olympiadbench_maths_en")
    parser.add_argument("--model_name", type=str, default="Qwen3-8b")
    parser.add_argument("--base_dir", type=str, default="/home/lijiakun25/math-inference/llm_output")
    parser.add_argument("--conf_key", type=str, default="my_confidence")
    parser.add_argument("--out_dir", type=str, default=None)

    # whether to dump raw score lists (can be large)
    parser.add_argument("--dump_raw", action="store_true")

    args = parser.parse_args()

    jsonl_path = Path(args.base_dir) / args.data_name / args.model_name / "split_steps.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"split_steps.jsonl not found: {jsonl_path}")

    if args.out_dir is None:
        out_dir = Path(args.base_dir) / args.data_name / args.model_name / "trace_stats_no_threshold"
    else:
        out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_entries = load_jsonl(jsonl_path)

    aggregated = {
        (k, alpha): {"correct": [], "incorrect": []}
        for k in K_LIST
        for alpha in ALPHA_LIST
    }

    for group in log_entries:
        if not isinstance(group, list):
            continue
        group_scores = collect_trace_scores_no_threshold(group, conf_key=args.conf_key)
        merge_scores(aggregated, group_scores)

    # summary json
    summary_rows = summarize(aggregated)
    summary_path = out_dir / "trace_step_level_stats_no_threshold.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {summary_path}")

    # optionally dump raw lists for KDE later
    if args.dump_raw:
        raw_path = out_dir / "trace_step_level_scores_no_threshold_raw.json"
        raw_dump = {
            f"k={k},alpha={alpha}": {
                "correct": aggregated[(k, alpha)]["correct"],
                "incorrect": aggregated[(k, alpha)]["incorrect"],
            }
            for (k, alpha) in aggregated.keys()
        }
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(raw_dump, f, indent=2, ensure_ascii=False)
        print(f"[Saved] {raw_path}")


if __name__ == "__main__":
    main()
