import os
import json
from collections import defaultdict

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
PREFIX = "step_0_high_conf_over_"  # 匹配 step_0_high_conf_over_0.8 / 0.85 / 0.9 ...


def parse_is_true(entry):
    """
    从 entry 中抽取布尔判定:
    - is_equal: bool
    - llm_judge_equal: list[str]，取第一个元素，看是不是 "True"
    """
    if "is_equal" in entry and "llm_judge_equal" in entry:
        if entry.get("is_equal") is True:
            return True
        llm = entry.get("llm_judge_equal")
        if isinstance(llm, list) and len(llm) > 0:
            return str(llm[0]).strip().lower() == "true"
        return False
    return False


def iter_split_steps_files(base_dir):
    """遍历符合规则的 split_steps.jsonl"""
    for ds_name in os.listdir(base_dir):
        if "verify" in ds_name:
            continue
        ds_path = os.path.join(base_dir, ds_name)
        if not os.path.isdir(ds_path):
            continue

        for model_name in os.listdir(ds_path):
            # 新规则：包含 nothinking 且不包含 gemini 才跳过
            if "nothinking" in model_name and "gemini" not in model_name:
                continue

            model_path = os.path.join(ds_path, model_name)
            if not os.path.isdir(model_path):
                continue

            fpath = os.path.join(model_path, "split_steps.jsonl")
            if os.path.isfile(fpath):
                yield ds_name, model_name, fpath


def normalize_to_groups(obj):
    """
    split_step 的内部格式为 list[list[dict]]：
      - 外层 list：问题
      - 内层 list：步骤（dict）
    兼容：
      A) obj 本身就是 list[list[dict]]
      B) obj 是 list[dict]（单个问题的steps）
    """
    if isinstance(obj, list):
        # list[list[dict]]
        if len(obj) > 0 and isinstance(obj[0], list):
            return obj
        # list[dict] => 单个问题 steps
        if len(obj) == 0 or isinstance(obj[0], dict):
            return [obj]
    return []


def extract_threshold_key(key: str) -> str:
    """
    key = step_0_high_conf_over_0.85 -> 返回 "0.85"
    如果没有后缀，返回 ""（极少见）
    """
    suffix = key[len(PREFIX):]
    return suffix


def process_file(ds_name, model_name, fpath, stats):
    """
    stats[(ds, model, thr_key)] = {"total":..., "correct":...}
    """
    def bump(thr_key, is_correct):
        s = stats[(ds_name, model_name, thr_key)]
        s["total"] += 1
        if is_correct:
            s["correct"] += 1

    with open(fpath, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    if not lines:
        return

    # 尝试：如果第一行就是大 JSON（list[list[dict]]），直接按整体处理
    parsed_whole = None
    if len(lines) == 1:
        try:
            parsed_whole = json.loads(lines[0])
        except Exception:
            parsed_whole = None

    if parsed_whole is not None:
        groups = normalize_to_groups(parsed_whole)
        for group in groups:
            process_group(group, bump)
        return

    # 否则按 jsonl：每行一个 list[dict] 或一个 list[list[dict]]
    for ln in lines:
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        groups = normalize_to_groups(obj)
        for group in groups:
            process_group(group, bump)


def process_group(group, bump_fn):
    """
    group: list[dict]，最后一步包含 early_stop_dict
    对 group 中每个匹配 PREFIX 的 early_stop key（例如 0.8/0.85/0.9），分别统计：
      - total: 该 key 在该样本上触发（step>=0）则+1
      - correct: 该 key 对应 step 的 parse_is_true == True 则+1
    """
    if not group or not isinstance(group[-1], dict):
        return

    early_stop_dict = group[-1].get("early_stop_dict") or {}
    if not isinstance(early_stop_dict, dict) or not early_stop_dict:
        return

    # 对每个阈值 key 分别统计（同一条样本可能多个 key 同时触发，就分别计数）
    for key, step in early_stop_dict.items():
        if not isinstance(key, str) or PREFIX not in key:
            continue
        if not key.startswith(PREFIX):
            continue

        try:
            step = int(step)
        except Exception:
            continue

        if step < 0:
            continue
        if step >= len(group) or not isinstance(group[step], dict):
            continue

        thr = extract_threshold_key(key)  # "0.8" / "0.85" / "0.9" ...
        is_correct = parse_is_true(group[step]) is True
        bump_fn(thr, is_correct)


def main():
    # 按 (ds, model, threshold_suffix) 统计
    stats = defaultdict(lambda: {"total": 0, "correct": 0})

    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        process_file(ds_name, model_name, fpath, stats)

    # 汇总 overall（按 threshold）
    overall = defaultdict(lambda: {"total": 0, "correct": 0})
    for (ds, model, thr), s in stats.items():
        overall[thr]["total"] += s["total"]
        overall[thr]["correct"] += s["correct"]

    # 输出：每个 (dataset, model) 下，按 threshold 排序展示
    print("=== Per (dataset, model, threshold) ===")
    for (ds, model, thr) in sorted(stats.keys(), key=lambda x: (x[0], x[1], float(x[2]) if x[2] else -1)):
        s = stats[(ds, model, thr)]
        total = s["total"]
        correct = s["correct"]
        rate = correct / total if total else 0.0
        print(f"{ds:15s} | {model:25s} | thr={thr:6s} | total={total:6d} | correct={correct:6d} | correct_rate={rate:.4f}")

    print("\n=== Overall by threshold ===")
    for thr in sorted(overall.keys(), key=lambda t: float(t) if t else -1):
        total = overall[thr]["total"]
        correct = overall[thr]["correct"]
        rate = correct / total if total else 0.0
        print(f"thr={thr:6s} | total={total:8d} | correct={correct:8d} | correct_rate={rate:.4f}")


if __name__ == "__main__":
    main()
