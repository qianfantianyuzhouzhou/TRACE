import os
import json
from collections import defaultdict

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
CONF_KEY = "my_confidence"
CONF_THRESHOLD = 0.75
MIN_STEPS = 3  # len(group) < 3 的问题不计入

from utils.grader import math_equal  # 这次不用也没关系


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
    v = entry.get(CONF_KEY, None)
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
            if "nothinking" in model_name or "lama" not in model_name:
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


def safe_mean(sum_v, count):
    return (sum_v / count) if count else 0.0


def safe_mean_step(step_hist):
    total = sum(step_hist.values())
    if total == 0:
        return 0.0
    return sum(step * cnt for step, cnt in step_hist.items()) / total


def process_group_first_high_conf(group, agg):
    """
    对一个问题（group）：
      - 若 len(group) < MIN_STEPS: 直接跳过
      - 找第一个 conf >= CONF_THRESHOLD 的 step index i
      - 统计该 step 的：
          * 正/错 (parse_is_true)
          * step index 分布
          * confidence 的 sum / count（用于平均值）
    agg:
      {
        "kept_questions": int,   # len>=MIN_STEPS 的题数
        "skipped_short": int,    # len<MIN_STEPS 跳过的题数

        "correct": {"count": int, "step_hist": {i:cnt}, "conf_sum": float},
        "wrong":   {"count": int, "step_hist": {i:cnt}, "conf_sum": float},
      }
    """
    if not group:
        return

    if len(group) < MIN_STEPS:
        agg["skipped_short"] += 1
        return

    agg["kept_questions"] += 1

    first_idx = None
    first_entry = None
    first_conf = None

    for i, entry in enumerate(group):
        if not isinstance(entry, dict):
            continue
        conf = get_conf(entry)
        if conf is None or conf < CONF_THRESHOLD:
            continue
        first_idx = i
        first_entry = entry
        first_conf = conf
        break

    if first_entry is None:
        # 这题没有出现过 conf>=阈值，不计入高置信统计
        return

    is_true = parse_is_true(first_entry)
    cat = "correct" if is_true else "wrong"

    agg[cat]["count"] += 1
    agg[cat]["step_hist"][first_idx] += 1
    agg[cat]["conf_sum"] += float(first_conf)


def process_file_streaming(fpath):
    stats = {
        "kept_questions": 0,
        "skipped_short": 0,
        "correct": {"count": 0, "step_hist": defaultdict(int), "conf_sum": 0.0},
        "wrong":   {"count": 0, "step_hist": defaultdict(int), "conf_sum": 0.0},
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


def merge_stats(dst, src):
    dst["kept_questions"] += src["kept_questions"]
    dst["skipped_short"] += src["skipped_short"]
    for cat in ("correct", "wrong"):
        dst[cat]["count"] += src[cat]["count"]
        dst[cat]["conf_sum"] += src[cat]["conf_sum"]
        for step, cnt in src[cat]["step_hist"].items():
            dst[cat]["step_hist"][step] += cnt


def format_stats_line(stats):
    kept = stats["kept_questions"]
    skipped = stats["skipped_short"]
    total_high = stats["correct"]["count"] + stats["wrong"]["count"]
    correct = stats["correct"]["count"]
    wrong = stats["wrong"]["count"]

    acc = safe_mean(correct, total_high)  # correct / total_high
    cov = safe_mean(total_high, kept)     # total_high / kept (在非短题里出现过高置信的比例)

    mean_conf_correct = safe_mean(stats["correct"]["conf_sum"], correct)
    mean_conf_wrong = safe_mean(stats["wrong"]["conf_sum"], wrong)
    mean_conf_all = safe_mean(stats["correct"]["conf_sum"] + stats["wrong"]["conf_sum"], total_high)

    mean_step_correct = safe_mean_step(stats["correct"]["step_hist"])
    mean_step_wrong = safe_mean_step(stats["wrong"]["step_hist"])
    mean_step_all = safe_mean_step(
        defaultdict(int, {
            **stats["correct"]["step_hist"],
            **{k: stats["wrong"]["step_hist"][k] + stats["correct"]["step_hist"].get(k, 0) for k in stats["wrong"]["step_hist"].keys()}
        })
    )
    # 上面 mean_step_all 写得有点绕，下面用更直白的方式重算一次：
    merged_hist = defaultdict(int)
    for k, v in stats["correct"]["step_hist"].items():
        merged_hist[k] += v
    for k, v in stats["wrong"]["step_hist"].items():
        merged_hist[k] += v
    mean_step_all = safe_mean_step(merged_hist)

    return (
        f"kept={kept} skipped_short={skipped} | "
        f"high_conf_first={total_high} (coverage={cov:.4f}, acc={acc:.4f}) | "
        f"mean_conf(all/corr/wrong)={mean_conf_all:.4f}/{mean_conf_correct:.4f}/{mean_conf_wrong:.4f} | "
        f"mean_step(all/corr/wrong)={mean_step_all:.2f}/{mean_step_correct:.2f}/{mean_step_wrong:.2f}"
    )


def main():
    overall = {
        "kept_questions": 0,
        "skipped_short": 0,
        "correct": {"count": 0, "step_hist": defaultdict(int), "conf_sum": 0.0},
        "wrong":   {"count": 0, "step_hist": defaultdict(int), "conf_sum": 0.0},
    }

    file_idx = 0
    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        file_idx += 1
        file_stats = process_file_streaming(fpath)

        print(
            f"[{file_idx:04d}] {ds_name} | {model_name} | {os.path.basename(fpath)}\n"
            f"      {format_stats_line(file_stats)}"
        )

        merge_stats(overall, file_stats)

    print("\n=== Overall: first high-conf (>=0.75) stats (excluding short questions) ===")
    print(format_stats_line(overall))

    # 如果你想看 step 分布细节（可选）
    print("\nStep distribution (first high-conf step) [overall]:")
    for cat in ("correct", "wrong"):
        hist = overall[cat]["step_hist"]
        top = sorted(hist.items(), key=lambda x: x[0])[:30]  # 前 30 步
        print(f"{cat}: " + ", ".join([f"{k}:{v}" for k, v in top]))


if __name__ == "__main__":
    main()
