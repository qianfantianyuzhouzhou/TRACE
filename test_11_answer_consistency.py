import os
import json
import re
from collections import defaultdict
from statistics import mean

from utils.grader import math_equal

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
MIN_STEPS = 3

# 如果 early_stop_dict 的 value 是 1-based step index，改成 True
STOP_INDEX_IS_ONE_BASED = False

# single-step thresholds
SINGLE_THRESHOLDS = [0.8, 0.85, 0.9]

# ours params
K_LIST = [4, 5, 6, 7, 8]
ALPHA_LIST = [0.3, 0.5, 0.7]
OURS_THRESHOLDS = [0.7, 0.8, 0.9]

# 是否包含 gpqa（你之前很多脚本排除了）
INCLUDE_GPQA = True

# ---------------- patterns ----------------
PAT_SINGLE = re.compile(r"^step_0_high_conf_over_([0-9]*\.?[0-9]+)$")
PAT_OURS = re.compile(r"^ans_freq_conf_score_over_([0-9]*\.?[0-9]+)_k(\d+)_alpha([0-9]*\.?[0-9]+)$")


def normalize_to_groups(obj):
    # obj: list[dict] or list[list[dict]]
    if isinstance(obj, list):
        if len(obj) > 0 and isinstance(obj[0], list):
            return obj
        if len(obj) == 0 or isinstance(obj[0], dict):
            return [obj]
    return []


def iter_split_steps_files(base_dir):
    """
    按你的习惯遍历 split_steps.jsonl
    这里默认只看包含 'lama' 的模型、排除 nothinking（你可自行改）
    """
    for ds_name in os.listdir(base_dir):
        if "verify" in ds_name:
            continue
        if (not INCLUDE_GPQA) and ("gpqa" in ds_name.lower()):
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
    Consistency@K: 在窗口内与 stop_idx 的答案相同的比例
    window = [max(0, stop_idx-K+1), stop_idx]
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

    same = 0
    total = 0
    for step in window:
        a = get_answer(step)
        if a is None:
            continue
        total += 1
        try:
            if math_equal(a, a_stop):
                same += 1
        except Exception:
            # math_equal 偶尔可能炸，保守跳过该 step
            pass

    if total == 0:
        return None
    return same / total


def add_stat(bucket, value):
    bucket["n"] += 1
    bucket["sum"] += value
    bucket["vals"].append(value)


def summarize_bucket(bucket):
    n = bucket["n"]
    if n == 0:
        return None
    vals = sorted(bucket["vals"])
    def q(p):
        # 简单分位数
        idx = int(round(p * (len(vals) - 1)))
        return vals[max(0, min(len(vals) - 1, idx))]

    return {
        "n": n,
        "mean": bucket["sum"] / n,
        "p25": q(0.25),
        "p50": q(0.50),
        "p75": q(0.75),
    }


def main():
    # 结果结构：
    # results[ds_name]["single"][(thr, evalK)] -> stats
    # results[ds_name]["ours"][(k, alpha, thr)] -> stats
    results = defaultdict(lambda: {
        "meta": defaultdict(int),
        "single": defaultdict(lambda: {"n": 0, "sum": 0.0, "vals": []}),
        "ours": defaultdict(lambda: {"n": 0, "sum": 0.0, "vals": []}),
    })

    file_idx = 0
    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        file_idx += 1
        print(f"[{file_idx:04d}] reading {ds_name} | {model_name}")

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
                        results[ds_name]["meta"]["skipped_short"] += 1
                        continue
                    results[ds_name]["meta"]["kept"] += 1

                    last = group[-1]
                    if not isinstance(last, dict):
                        continue
                    es = last.get("early_stop_dict", None)
                    if not isinstance(es, dict) or len(es) == 0:
                        continue

                    # 遍历所有触发规则（你说 early_stop_dict 只存触发的）
                    for key, raw_idx in es.items():
                        stop_idx = safe_stop_idx(raw_idx)
                        if stop_idx is None or stop_idx >= len(group):
                            continue

                        # --- single-step ---
                        m = PAT_SINGLE.match(key)
                        if m:
                            thr = float(m.group(1))
                            # 只统计你关心的阈值集合（避免日志里其它 thr 造成噪声）
                            if thr not in SINGLE_THRESHOLDS:
                                continue

                            # single-step 的一致性我们对多个 K 都算，便于和 ours 对齐
                            for evalK in K_LIST:
                                c = answer_consistency_against_stop(group, stop_idx, evalK)
                                if c is None:
                                    continue
                                cfg = (thr, evalK)
                                add_stat(results[ds_name]["single"][cfg], c)
                            continue

                        # --- ours ---
                        m = PAT_OURS.match(key)
                        if m:
                            thr = float(m.group(1))
                            k = int(m.group(2))
                            alpha = float(m.group(3))

                            if thr not in OURS_THRESHOLDS:
                                continue
                            if k not in K_LIST:
                                continue
                            if alpha not in ALPHA_LIST:
                                continue

                            # ours 的一致性用它自身的窗口 k（与定义一致）
                            c = answer_consistency_against_stop(group, stop_idx, k)
                            if c is None:
                                continue
                            cfg = (k, alpha, thr)
                            add_stat(results[ds_name]["ours"][cfg], c)
                            continue

    # -------- print results per dataset --------
    print("\n\n==================== Answer Consistency Comparison (per dataset) ====================\n")

    for ds_name in sorted(results.keys()):
        kept = results[ds_name]["meta"]["kept"]
        skipped = results[ds_name]["meta"]["skipped_short"]
        print(f"## Dataset: {ds_name} | kept={kept}, skipped_short={skipped}\n")

        # --- single ---
        single_cfgs = sorted(results[ds_name]["single"].keys(), key=lambda x: (x[0], x[1]))
        if single_cfgs:
            print("[Single-step] key = step_0_high_conf_over_{thr}")
            print("thr\tK\t n\t mean_cons\t p25\t p50\t p75")
            for (thr, K) in single_cfgs:
                s = summarize_bucket(results[ds_name]["single"][(thr, K)])
                if s is None:
                    continue
                print(f"{thr:.2f}\t{K}\t{s['n']}\t{s['mean']:.4f}\t{s['p25']:.4f}\t{s['p50']:.4f}\t{s['p75']:.4f}")
            print()
        else:
            print("[Single-step] no matched triggers.\n")

        # --- ours ---
        ours_cfgs = sorted(results[ds_name]["ours"].keys(), key=lambda x: (x[0], x[1], x[2]))  # k, alpha, thr
        if ours_cfgs:
            print("[Multi-step (ours)] key = ans_freq_conf_score_over_{thr}_k{k}_alpha{alpha}")
            print("k\talpha\tthr\t n\t mean_cons\t p25\t p50\t p75")
            for (k, alpha, thr) in ours_cfgs:
                s = summarize_bucket(results[ds_name]["ours"][(k, alpha, thr)])
                if s is None:
                    continue
                print(f"{k}\t{alpha:.1f}\t{thr:.2f}\t{s['n']}\t{s['mean']:.4f}\t{s['p25']:.4f}\t{s['p50']:.4f}\t{s['p75']:.4f}")
            print()
        else:
            print("[Multi-step (ours)] no matched triggers.\n")

        print("-" * 90 + "\n")


if __name__ == "__main__":
    main()
