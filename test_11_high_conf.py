import os
import json
from collections import defaultdict

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
CONF_KEY = "my_confidence"
CONF_THRESHOLD = 0.75
MIN_STEPS = 3

from utils.grader import math_equal  # 这次不用也没关系


def parse_is_true(entry):
    """
    兼容两种字段：
      - entry["is_equal"] == True
      - entry["llm_judge_equal"][0] == "true"
    """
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
            # 你当前的筛选：排除 nothinking；并且只保留包含 lama 的
            if "nothinking" in model_name or "lama" not in model_name:
                continue

            model_path = os.path.join(ds_path, model_name)
            if not os.path.isdir(model_path):
                continue

            fpath = os.path.join(model_path, "split_steps.jsonl")
            if os.path.isfile(fpath):
                yield ds_name, model_name, fpath


def normalize_to_groups(obj):
    """
    兼容两种形式：
      1) obj 是 [ {step1}, {step2}, ... ]               -> 单组
      2) obj 是 [ [ {..}, {..} ], [ {..}, ... ], ... ] -> 多组
    """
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


def new_step_bucket():
    """
    按 first high-conf step 分桶的统计：
      - first_correct / first_wrong: first high-conf 那一步本身是否正确
      - final_correct / final_wrong: 模型最终（group[-1]）是否正确
      - 2x2: first 与 final 的交叉
    """
    return {
        "n": 0,
        "first_correct": 0,
        "first_wrong": 0,
        "final_correct": 0,
        "final_wrong": 0,
        "firstC_finalC": 0,
        "firstC_finalW": 0,
        "firstW_finalC": 0,
        "firstW_finalW": 0,
        "conf_sum": 0.0,
    }


def process_group_first_high_conf(group, agg):
    """
    统计：
      - final_ok / final_total：模型本身最终是否做对（看 group[-1]）
      - final_ok_in_high / high_total：在“出现 first high-conf”的题里，最终是否做对
      - correct/wrong step_hist：first high-conf 那一步本身的正确/错误 + step分布
      - by_step[step]：在该 step 发生 first high-conf 的样本里，final 是否做对（以及2x2）
    """
    if not group:
        return

    # 短题过滤
    if len(group) < MIN_STEPS:
        agg["skipped_short"] += 1
        return

    agg["kept_questions"] += 1

    # (A) 模型本身最终是否能做对：看最后一步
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
        # 这题没有出现过 conf>=阈值，不计入 high-conf 子集
        return

    # high-conf 子集的最终正确率（可选但常用）
    agg["high_total"] += 1
    if final_is_true:
        agg["final_ok_in_high"] += 1

    # first high-conf 那一步本身的正确/错误（你原先的）
    first_is_true = parse_is_true(first_entry)
    cat = "correct" if first_is_true else "wrong"

    agg[cat]["count"] += 1
    agg[cat]["step_hist"][first_idx] += 1
    agg[cat]["conf_sum"] += float(first_conf)

    # ✅ 新增：按 step 分桶，统计 final 是否正确 + 2x2
    b = agg["by_step"][first_idx]
    b["n"] += 1
    b["conf_sum"] += float(first_conf)

    if first_is_true:
        b["first_correct"] += 1
    else:
        b["first_wrong"] += 1

    if final_is_true:
        b["final_correct"] += 1
    else:
        b["final_wrong"] += 1

    if first_is_true and final_is_true:
        b["firstC_finalC"] += 1
    elif first_is_true and (not final_is_true):
        b["firstC_finalW"] += 1
    elif (not first_is_true) and final_is_true:
        b["firstW_finalC"] += 1
    else:
        b["firstW_finalW"] += 1


def process_file_streaming(fpath):
    stats = {
        "kept_questions": 0,
        "skipped_short": 0,

        # 最终正确率（模型本身能否做对）
        "final_total": 0,
        "final_ok": 0,

        # 出现 first-high-conf 的题里，最终正确率
        "high_total": 0,
        "final_ok_in_high": 0,

        "correct": {"count": 0, "step_hist": defaultdict(int), "conf_sum": 0.0},
        "wrong":   {"count": 0, "step_hist": defaultdict(int), "conf_sum": 0.0},

        # 新增：按 first high-conf step 分桶
        "by_step": defaultdict(new_step_bucket),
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

    # merge by_step
    for step, sb in src.get("by_step", {}).items():
        db = dst["by_step"][step]
        for k in (
            "n",
            "first_correct", "first_wrong",
            "final_correct", "final_wrong",
            "firstC_finalC", "firstC_finalW",
            "firstW_finalC", "firstW_finalW",
        ):
            db[k] += sb.get(k, 0)
        db["conf_sum"] += sb.get("conf_sum", 0.0)


def format_stats_line(stats):
    kept = stats["kept_questions"]
    skipped = stats["skipped_short"]

    # first-high-conf 基本统计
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

    # 模型本身最终正确率
    final_acc_all = safe_mean(stats["final_ok"], stats["final_total"])

    # high-conf 子集的最终正确率
    final_acc_in_high = safe_mean(stats["final_ok_in_high"], stats["high_total"])

    return (
        f"kept={kept} skipped_short={skipped} | "
        f"final_acc_all={final_acc_all:.4f} (final_ok={stats['final_ok']}/{stats['final_total']}) | "
        f"first_high_conf={total_high} (coverage={cov:.4f}, first_step_acc={acc_first:.4f}) | "
        f"final_acc_in_high={final_acc_in_high:.4f} (final_ok_in_high={stats['final_ok_in_high']}/{stats['high_total']}) | "
        f"mean_conf(all/corr/wrong)={mean_conf_all:.4f}/{mean_conf_correct:.4f}/{mean_conf_wrong:.4f} | "
        f"mean_step(all/corr/wrong)={mean_step_all:.2f}/{mean_step_correct:.2f}/{mean_step_wrong:.2f}"
    )


def print_step_distribution_first(overall):
    print("\nStep distribution (first high-conf step) [overall]:")
    for cat in ("correct", "wrong"):
        hist = overall[cat]["step_hist"]
        top = sorted(hist.items(), key=lambda x: x[0])[:200]  # 你想截断多少随你
        print(f"{cat}: " + ", ".join([f"{k}:{v}" for k, v in top]))


def print_per_step_bucket(overall, max_steps=200):
    """
    按 first high-conf step 分桶输出：
      - 该 step 的样本数 n
      - first_step_acc
      - final_acc（你要的：这一步早停样本里最终是否做对）
      - 2x2
    """
    print("\nPer-step early-stop bucket stats (by first high-conf step):")
    steps = sorted(overall["by_step"].keys())
    for step in steps[:max_steps]:
        b = overall["by_step"][step]
        n = b["n"]
        if n <= 0:
            continue

        first_acc = b["first_correct"] / n
        final_acc = b["final_correct"] / n
        mean_conf = b["conf_sum"] / n

        print(
            f"step={step:>3d} n={n:>4d} | "
            f"first_acc={first_acc:.4f} (C/W={b['first_correct']}/{b['first_wrong']}) | "
            f"final_acc={final_acc:.4f} (C/W={b['final_correct']}/{b['final_wrong']}) | "
            f"2x2: CC={b['firstC_finalC']} CW={b['firstC_finalW']} "
            f"WC={b['firstW_finalC']} WW={b['firstW_finalW']} | "
            f"mean_conf={mean_conf:.4f}"
        )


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
        "by_step": defaultdict(new_step_bucket),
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

    print_step_distribution_first(overall)
    print_per_step_bucket(overall, max_steps=300)


if __name__ == "__main__":
    main()
