import os
import json
from collections import defaultdict

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
CONF_KEYS = ["my_confidence"]
CONF_THRESHOLD = 0.75

from utils.grader import math_equal  # 这次其实用不到了，但保留无妨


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
            if "nothinking" in model_name and "llama" not in model_name:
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
        if len(obj) == 0 or isinstance(obj[0], dict):
            return [obj]
    return []


def process_group_first_high_conf(group, agg):
    """
    对一个问题（group）：
      找第一个 conf >= 0.75 的 step index i
      - 如果没有，就跳过
      - 如果有：
          用 parse_is_true 判这个 step 正/错
          分类到 "correct" 或 "wrong"
          并记录它出现在第几步 i
    agg 结构：
      {
        "correct": {"count": int, "step_hist": {step_idx: cnt, ...}},
        "wrong":   {"count": int, "step_hist": {step_idx: cnt, ...}},
      }
    """
    if not group or len(group) == 0:
        return

    first_idx = None
    first_entry = None

    for i, entry in enumerate(group):
        if not isinstance(entry, dict):
            continue
        conf = get_conf(entry)
        if conf is None or conf < CONF_THRESHOLD:
            continue
        first_idx = i
        first_entry = entry
        break

    if first_entry is None:
        return

    is_true = parse_is_true(first_entry)
    cat = "correct" if is_true else "wrong"

    agg[cat]["count"] += 1
    agg[cat]["step_hist"][first_idx] += 1


def safe_mean_step(step_hist):
    total = sum(step_hist.values())
    if total == 0:
        return 0.0
    s = sum(step * cnt for step, cnt in step_hist.items())
    return s / total


def process_file_streaming(fpath):
    """
    返回该文件的 stats:
      {
        "correct": {"count": X, "step_hist": {step_idx: cnt, ...}},
        "wrong":   {"count": Y, "step_hist": {step_idx: cnt, ...}},
      }
    """
    stats = {
        "correct": {"count": 0, "step_hist": defaultdict(int)},
        "wrong":   {"count": 0, "step_hist": defaultdict(int)},
    }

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
                process_group_first_high_conf(group, stats)

    return stats


def format_stats_line(stats):
    """
    简单打印：高置信 step 的数量 + 正确率 + 平均 step index
    """
    total = stats["correct"]["count"] + stats["wrong"]["count"]
    correct = stats["correct"]["count"]
    wrong = stats["wrong"]["count"]
    acc = correct / total if total else 0.0

    mean_step_correct = safe_mean_step(stats["correct"]["step_hist"])
    mean_step_wrong = safe_mean_step(stats["wrong"]["step_hist"])

    return (
        f"total_high_conf={total} (correct={correct}, wrong={wrong}, acc={acc:.4f}), "
        f"mean_step_correct={mean_step_correct:.2f}, mean_step_wrong={mean_step_wrong:.2f}"
    )


def merge_stats(dst, src):
    for cat in ("correct", "wrong"):
        dst[cat]["count"] += src[cat]["count"]
        for step, cnt in src[cat]["step_hist"].items():
            dst[cat]["step_hist"][step] += cnt


def main():
    overall = {
        "correct": {"count": 0, "step_hist": defaultdict(int)},
        "wrong":   {"count": 0, "step_hist": defaultdict(int)},
    }

    file_idx = 0
    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        file_idx += 1
        file_stats = process_file_streaming(fpath)

        # 每个文件处理完就输出一次
        print(
            f"[{file_idx:04d}] {ds_name} | {model_name} | {os.path.basename(fpath)}\n"
            f"      {format_stats_line(file_stats)}"
        )

        merge_stats(overall, file_stats)

    print("\n=== Overall: first high-conf (>=0.75) step stats ===")
    total = overall["correct"]["count"] + overall["wrong"]["count"]
    correct = overall["correct"]["count"]
    wrong = overall["wrong"]["count"]
    acc = correct / total if total else 0.0
    mean_step_correct = safe_mean_step(overall["correct"]["step_hist"])
    mean_step_wrong = safe_mean_step(overall["wrong"]["step_hist"])

    print(
        f"total_high_conf={total} (correct={correct}, wrong={wrong}, acc={acc:.4f}), "
        f"mean_step_correct={mean_step_correct:.2f}, mean_step_wrong={mean_step_wrong:.2f}"
    )

    # 如果你想看看分布细节，也可以顺带打印一下 step 直方图（比如前 10 个 step）
    print("\nStep distribution (first high-conf step):")
    for cat in ("correct", "wrong"):
        print(f"{cat}:")
        hist = overall[cat]["step_hist"]
        for step in sorted(hist.keys())[:20]:  # 只看前 20 个 step，防止太长
            print(f"  step={step:3d} -> count={hist[step]}")


if __name__ == "__main__":
    main()
