import os
import json
from collections import defaultdict

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
CONF_KEYS = ["my_confidence"]

from utils.grader import math_equal


def parse_is_true(entry):
    if "is_equal" in entry and "llm_judge_equal" in entry:
        if entry.get("is_equal") is True:
            return True
        llm = entry.get("llm_judge_equal")
        if isinstance(llm, list) and len(llm) > 0:
            return str(llm[0]).strip().lower() == "true"
        return False
    return False


def get_conf(entry):
    if not isinstance(entry, dict):
        return None
    v = entry.get(CONF_KEYS[0], None)
    if v is None:
        return None
    if isinstance(v, list) and len(v) > 0:
        v = v[0]
    if isinstance(v, bool):
        return None
    try:
        return float(v)
    except Exception:
        return None


def iter_split_steps_files(base_dir):
    for ds_name in os.listdir(base_dir):
        if "verify" in ds_name:
            continue
        ds_path = os.path.join(base_dir, ds_name)
        if not os.path.isdir(ds_path):
            continue

        for model_name in os.listdir(ds_path):
            if "nothinking" in model_name and "gemini" not in model_name:
                continue

            model_path = os.path.join(ds_path, model_name)
            if not os.path.isdir(model_path):
                continue

            fpath = os.path.join(model_path, "split_steps.jsonl")
            if os.path.isfile(fpath):
                yield ds_name, model_name, fpath


def normalize_to_groups(obj):
    if isinstance(obj, list):
        if len(obj) > 0 and isinstance(obj[0], list):
            return obj
        if len(obj) == 0 or isinstance(obj[0], dict):
            return [obj]
    return []


def process_group_answer_switch(group, agg):
    if not group or len(group) < 2:
        return

    for i in range(1, len(group)):
        prev = group[i - 1]
        cur = group[i]
        if not isinstance(prev, dict) or not isinstance(cur, dict):
            continue

        a_prev = prev.get("answer", None)
        a_cur = cur.get("answer", None)
        if a_prev is None or a_cur is None:
            continue

        # 只统计答案切换
        if math_equal(a_prev, a_cur):
            continue

        conf_prev = get_conf(prev)
        conf_cur = get_conf(cur)
        if conf_prev is None or conf_cur is None:
            continue

        delta = conf_cur - conf_prev

        prev_true = parse_is_true(prev)
        cur_true = parse_is_true(cur)

        if prev_true and (not cur_true):
            key = "T2F"
        elif (not prev_true) and cur_true:
            key = "F2T"
        elif (not prev_true) and (not cur_true):
            key = "F2F"
        else:
            # T2T 不统计
            continue

        agg[key]["sum_delta"] += delta
        agg[key]["count"] += 1


def safe_mean(sum_delta, count):
    return (sum_delta / count) if count else 0.0


def process_file_streaming(fpath):
    """
    返回该文件的 stats: dict(cat -> {sum_delta, count})
    """
    file_stats = defaultdict(lambda: {"sum_delta": 0.0, "count": 0})

    with open(fpath, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue

            # 兼容：一行可能是 list[list[dict]] 或 list[dict]
            for group in normalize_to_groups(obj):
                process_group_answer_switch(group, file_stats)

    return file_stats


def format_stats_line(stats, cats=("T2F", "F2T", "F2F")):
    parts = []
    for c in cats:
        s = stats.get(c, {"sum_delta": 0.0, "count": 0})
        mean_delta = safe_mean(s["sum_delta"], s["count"])
        parts.append(f"{c}: n={s['count']} meanΔ={mean_delta:+.6f}")
    return " | ".join(parts)


def main():
    cats = ("T2F", "F2T", "F2F")

    overall = defaultdict(lambda: {"sum_delta": 0.0, "count": 0})

    file_idx = 0
    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        file_idx += 1
        file_stats = process_file_streaming(fpath)

        # 每个文件处理完就输出
        print(
            f"[{file_idx:04d}] {ds_name} | {model_name} | {os.path.basename(fpath)}\n"
            f"      {format_stats_line(file_stats, cats)}"
        )

        # 累加到 overall
        for c in cats:
            overall[c]["sum_delta"] += file_stats[c]["sum_delta"]
            overall[c]["count"] += file_stats[c]["count"]

    print("\n=== Overall: mean Δconf on answer switch ===")
    for c in cats:
        mean_delta = safe_mean(overall[c]["sum_delta"], overall[c]["count"])
        print(f"{c} | count={overall[c]['count']:10d} | mean_delta_conf={mean_delta:+.6f}")


if __name__ == "__main__":
    main()
