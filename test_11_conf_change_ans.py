import os
import json
from collections import defaultdict

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"

# 你日志里 confidence 可能的字段名：按实际情况删改/补充
CONF_KEYS = [
    "my_confidence"
]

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
    """尽可能从 entry 里取出一个 float confidence。取不到就返回 None。"""
    if not isinstance(entry, dict):
        return None

    for k in CONF_KEYS:
        if k in entry:
            v = entry.get(k)
            # list -> 取第一个
            if isinstance(v, list) and len(v) > 0:
                v = v[0]
            # bool 不当 conf
            if isinstance(v, bool):
                continue
            # 转 float
            try:
                return float(v)
            except Exception:
                continue

    # 你也可以在这里加一些你项目里的特殊字段解析
    return None


def iter_split_steps_files(base_dir):
    """遍历符合规则的 split_steps.jsonl"""
    for ds_name in os.listdir(base_dir):
        if "verify" in ds_name:
            continue
        ds_path = os.path.join(base_dir, ds_name)
        if not os.path.isdir(ds_path):
            continue

        for model_name in os.listdir(ds_path):
            # 包含 nothinking 且不包含 gemini 才跳过
            if "nothinking" in model_name and "gemini" not in model_name:
                continue

            model_path = os.path.join(ds_path, model_name)
            if not os.path.isdir(model_path):
                continue

            fpath = os.path.join(model_path, "split_steps.jsonl")
            if os.path.isfile(fpath):
                yield ds_name, model_name, fpath


def normalize_to_groups(obj):
    # split_step 内部格式：list[list[dict]]
    if isinstance(obj, list):
        if len(obj) > 0 and isinstance(obj[0], list):
            return obj
        # 若某行是 list[dict]（单样本 steps）
        if len(obj) == 0 or isinstance(obj[0], dict):
            return [obj]
    return []


def process_group_answer_switch(group, agg):
    """
    遍历相邻 step：
      若 answer 变化（math_equal == False），计算 Δconf = conf_next - conf_prev
      并按 (prev_truth, next_truth) 分类到：
        - T2F (对转错)
        - F2T (错转对)
        - F2F (错转错)
    agg: dict，包含每类的 sum_delta 和 count
    """
    if not group or len(group) < 2:
        return

    for i in range(1, len(group)):
        prev = group[i - 1]
        cur = group[i]
        if not isinstance(prev, dict) or not isinstance(cur, dict):
            continue

        # answer 必须都存在
        if "answer" not in prev or "answer" not in cur:
            continue
        a_prev = prev.get("answer")
        a_cur = cur.get("answer")

        # 只统计“答案发生切换”的地方
        try:
            same = math_equal(a_prev, a_cur)
        except Exception:
            same = (str(a_prev).strip() == str(a_cur).strip())

        if same:
            continue

        conf_prev = get_conf(prev)
        conf_cur = get_conf(cur)
        if conf_prev is None or conf_cur is None:
            continue

        delta = conf_cur - conf_prev

        prev_true = parse_is_true(prev)
        cur_true = parse_is_true(cur)

        if prev_true and (not cur_true):
            key = "T2F"  # 对转错
        elif (not prev_true) and cur_true:
            key = "F2T"  # 错转对
        elif (not prev_true) and (not cur_true):
            key = "F2F"  # 错转错
        else:
            # True->True（对转对）你没要求，默认不计
            continue

        agg[key]["sum_delta"] += delta
        agg[key]["count"] += 1


def process_file(ds_name, model_name, fpath, per_ds_model_stats):
    """
    per_ds_model_stats[(ds, model)][cat] = {"sum_delta":..., "count":...}
    """
    key = (ds_name, model_name)
    if key not in per_ds_model_stats:
        per_ds_model_stats[key] = defaultdict(lambda: {"sum_delta": 0.0, "count": 0})

    with open(fpath, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if not lines:
        return

    # 单行大 JSON（list[list[dict]]）
    if len(lines) == 1:
        try:
            obj = json.loads(lines[0])
            for group in normalize_to_groups(obj):
                process_group_answer_switch(group, per_ds_model_stats[key])
            return
        except Exception:
            pass

    # jsonl：每行一个样本（list[dict]）或一行里多样本（list[list[dict]]）
    for ln in lines:
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        for group in normalize_to_groups(obj):
            process_group_answer_switch(group, per_ds_model_stats[key])


def safe_mean(sum_delta, count):
    return (sum_delta / count) if count else 0.0


def main():
    per_ds_model_stats = {}

    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        process_file(ds_name, model_name, fpath, per_ds_model_stats)

    cats = ["T2F", "F2T", "F2F"]

    print("=== Per (dataset, model): mean Δconf on answer switch ===")
    for (ds, model) in sorted(per_ds_model_stats.keys(), key=lambda x: (x[0], x[1])):
        print(f"\n{ds:22s} | {model:30s}")
        for c in cats:
            s = per_ds_model_stats[(ds, model)].get(c, {"sum_delta": 0.0, "count": 0})
            mean_delta = safe_mean(s["sum_delta"], s["count"])
            print(f"  {c} | count={s['count']:8d} | mean_delta_conf={mean_delta:+.6f}")

    # overall
    overall = defaultdict(lambda: {"sum_delta": 0.0, "count": 0})
    for (_, _), stat_map in per_ds_model_stats.items():
        for c in cats:
            s = stat_map.get(c)
            if not s:
                continue
            overall[c]["sum_delta"] += s["sum_delta"]
            overall[c]["count"] += s["count"]

    print("\n=== Overall: mean Δconf on answer switch ===")
    for c in cats:
        mean_delta = safe_mean(overall[c]["sum_delta"], overall[c]["count"])
        print(f"{c} | count={overall[c]['count']:10d} | mean_delta_conf={mean_delta:+.6f}")


if __name__ == "__main__":
    main()
