import os
import json
from collections import defaultdict

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
CONF_KEY = "my_confidence"
CONF_THRESHOLD = 0.75
MIN_STEPS = 3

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
        if "verify" in ds_name or "gpqa" in ds_name:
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
    统计：
      - final_acc_all: 看 group[-1]
      - first_high_conf 的 coverage / first_step_acc: 看 first_entry
      - 额外输出你要的：按 first_idx 分桶的 final_correct / final_wrong step分布
    """
    if not group:
        return

    if len(group) < MIN_STEPS:
        agg["skipped_short"] += 1
        return

    agg["kept_questions"] += 1

    # (A) 模型最终是否正确（看最后一步）
    final_is_true = parse_is_true(group[-1])
    agg["final_total"] += 1
    if final_is_true:
        agg["final_ok"] += 1

    # (B) 找第一个 conf>=阈值 的 step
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
        return

    # 出现过 first-high-conf 的题（high 子集）
    agg["high_total"] += 1
    if final_is_true:
        agg["final_ok_in_high"] += 1

    # (C) 你原先的：first_entry 那一步本身是否正确
    first_is_true = parse_is_true(first_entry)
    cat = "correct" if first_is_true else "wrong"

    agg[cat]["count"] += 1
    agg[cat]["step_hist"][first_idx] += 1
    agg[cat]["conf_sum"] += float(first_conf)

    # ✅ 新增：按 first_idx 分桶的“最终是否正确”分布（你要的）
    if final_is_true:
        agg["final_correct"]["step_hist"][first_idx] += 1
    else:
        agg["final_wrong"]["step_hist"][first_idx] += 1


def process_file_streaming(fpath):
    stats = {
        "kept_questions": 0,
        "skipped_short": 0,

        "final_total": 0,
        "final_ok": 0,

        "high_total": 0,
        "final_ok_in_high": 0,

        # first_entry 的正确/错误分布（你原本的）
        "correct": {"count": 0, "step_hist": defaultdict(int), "conf_sum": 0.0},
        "wrong":   {"count": 0, "step_hist": defaultdict(int), "conf_sum": 0.0},

        # ✅ 新增：最终正确/错误在各 first_idx 的分布（你要的）
        "final_correct": {"step_hist": defaultdict(int)},
        "final_wrong":   {"step_hist": defaultdict(int)},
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
    for k in ("kept_questions", "skipped_short", "final_total", "final_ok", "high_total", "final_ok_in_high"):
        dst[k] += src[k]

    for cat in ("correct", "wrong"):
        dst[cat]["count"] += src[cat]["count"]
        dst[cat]["conf_sum"] += src[cat]["conf_sum"]
        for step, cnt in src[cat]["step_hist"].items():
            dst[cat]["step_hist"][step] += cnt

    # merge final_correct / final_wrong step hists
    for cat in ("final_correct", "final_wrong"):
        for step, cnt in src[cat]["step_hist"].items():
            dst[cat]["step_hist"][step] += cnt


def format_stats_line(stats):
    kept = stats["kept_questions"]
    skipped = stats["skipped_short"]

    total_high = stats["correct"]["count"] + stats["wrong"]["count"]
    correct = stats["correct"]["count"]
    wrong = stats["wrong"]["count"]

    acc_first = safe_mean(correct, total_high)     # first-high-conf step 自身正确率
    cov = safe_mean(total_high, kept)              # 在非短题里出现过 first-high-conf 的比例

    mean_conf_correct = safe_mean(stats["correct"]["conf_sum"], correct)
    mean_conf_wrong = safe_mean(stats["wrong"]["conf_sum"], wrong)
    mean_conf_all = safe_mean(stats["correct"]["conf_sum"] + stats["wrong"]["conf_sum"], total_high)

    merged_hist = defaultdict(int)
    for k, v in stats["correct"]["step_hist"].items():
        merged_hist[k] += v
    for k, v in stats["wrong"]["step_hist"].items():
        merged_hist[k] += v

    mean_step_all = safe_mean_step(merged_hist)
    mean_step_correct = safe_mean_step(stats["correct"]["step_hist"])
    mean_step_wrong = safe_mean_step(stats["wrong"]["step_hist"])

    final_acc_all = safe_mean(stats["final_ok"], stats["final_total"])
    final_acc_in_high = safe_mean(stats["final_ok_in_high"], stats["high_total"])

    return (
        f"kept={kept} skipped_short={skipped} | "
        f"final_acc_all={final_acc_all:.4f} (final_ok={stats['final_ok']}/{stats['final_total']}) | "
        f"first_high_conf={total_high} (coverage={cov:.4f}, first_step_acc={acc_first:.4f}) | "
        f"final_acc_in_high={final_acc_in_high:.4f} (final_ok_in_high={stats['final_ok_in_high']}/{stats['high_total']}) | "
        f"mean_conf(all/corr/wrong)={mean_conf_all:.4f}/{mean_conf_correct:.4f}/{mean_conf_wrong:.4f} | "
        f"mean_step(all/corr/wrong)={mean_step_all:.2f}/{mean_step_correct:.2f}/{mean_step_wrong:.2f}"
    )


def print_step_hist(title, hist, max_items=200):
    items = sorted(hist.items(), key=lambda x: x[0])[:max_items]
    print(f"{title}: " + ", ".join([f"{k}:{v}" for k, v in items]))


def main():
    overall = {
        "kept_questions": 0,
        "skipped_short": 0,
        "final_total": 0,
        "final_ok": 0,
        "high_total": 0,
        "final_ok_in_high": 0,
        "correct": {"count": 0, "step_hist": defaultdict(int), "conf_sum": 0.0},
        "wrong":   {"count": 0, "step_hist": defaultdict(int), "conf_sum": 0.0},
        "final_correct": {"step_hist": defaultdict(int)},
        "final_wrong":   {"step_hist": defaultdict(int)},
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

    # 1) 你原来的：first_entry 那一步本身对/错 的 step 分布
    print("\nStep distribution (first high-conf step) [first-entry correctness]:")
    print_step_hist("correct", overall["correct"]["step_hist"])
    print_step_hist("wrong", overall["wrong"]["step_hist"])

    # 2) ✅ 你要的：模型最终对/错 在各 first_idx 的 step 分布
    print("\nStep distribution (first high-conf step) [FINAL correctness (group[-1])]:")
    print_step_hist("correct", overall["final_correct"]["step_hist"])
    print_step_hist("wrong", overall["final_wrong"]["step_hist"])


if __name__ == "__main__":
    main()
