import os
import json
from transformers import AutoTokenizer

# ======================
# Config
# ======================
BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
TOKENIZER_PATH = "/home/lijiakun25/models/Qwen3-4b"
CONF_KEY = "my_confidence"
MIN_STEPS = 3

# multi-step policy grid
K_LIST = [4, 5, 6, 7, 8]
ALPHA_LIST = [0.3, 0.5, 0.7]
THRESHOLD_LIST = [
    round(0.7 + 0.025 * i, 3)
    for i in range(int((0.9 - 0.7) / 0.025) + 1)
]

# ======================
# Load tokenizer (ONCE)
# ======================
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, use_fast=True)

# ======================
# Utils
# ======================
def parse_is_true(entry):
    if not isinstance(entry, dict):
        return False
    if "is_equal" in entry and "llm_judge_equal" in entry:
        if entry.get("is_equal") is True:
            return True
        llm = entry.get("llm_judge_equal")
        if isinstance(llm, list) and len(llm) > 0:
            return str(llm[0]).strip().lower() == "true"
    return False


def get_conf(entry):
    if not isinstance(entry, dict):
        return None
    v = entry.get(CONF_KEY)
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


def get_step_text(entry):
    # 按你数据结构来的：actions_from_root 是 list，取最后一步文本
    steps = entry.get("actions_from_root", [])
    if not steps:
        return ""
    return steps[-1]


def get_answer(entry):
    # multi-step 需要答案字段
    # 如果你的字段名不是 "answer"，改这里即可
    return entry.get("answer", None)


def count_tokens(text):
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def normalize_to_groups(obj):
    if isinstance(obj, list):
        if len(obj) > 0 and isinstance(obj[0], list):
            return obj
        if len(obj) == 0 or isinstance(obj[0], dict):
            return [obj]
    return []


# ======================
# File iterator
# ======================
def iter_split_steps_files(base_dir):
    for ds_name in os.listdir(base_dir):
        if "verify" in ds_name or "gpqa" in ds_name:
            continue
        ds_path = os.path.join(base_dir, ds_name)
        if not os.path.isdir(ds_path):
            continue

        for model_name in os.listdir(ds_path):
            # if "nothinking" in model_name or "lama" not in model_name:
            #     continue
            if "emini" not in model_name:
                continue

            model_path = os.path.join(ds_path, model_name)
            fpath = os.path.join(model_path, "split_steps.jsonl")
            if os.path.isfile(fpath):
                yield ds_name, model_name, fpath


# ======================
# Multi-step early stop (first-trigger)
# ======================
def find_multistep_early_stop(group):
    """
    返回：dict[(k, alpha, th)] = stop_idx or None
    stop_idx 是第一次触发 early-stop 的 step index
    """
    T = len(group)
    results = {
        (k, alpha, th): None
        for k in K_LIST
        for alpha in ALPHA_LIST
        for th in THRESHOLD_LIST
    }

    answers = [get_answer(e) for e in group]
    confs = [(get_conf(e) or 0.0) for e in group]

    # 顺序扫描 t，保证 first-trigger
    for t in range(T):
        for k in K_LIST:
            if t + 1 < k:
                continue

            window_ans = answers[t - k + 1 : t + 1]
            window_conf = confs[t - k + 1 : t + 1]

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

            # 对每个答案算 score，触发对应 policies
            for ans, st in stats.items():
                freq = st["cnt"] / k
                avg_conf = st["conf_sum"] / st["cnt"]

                for alpha in ALPHA_LIST:
                    score = alpha * freq + (1.0 - alpha) * avg_conf

                    # threshold 越高越难触发；这里小列表直接扫即可
                    for th in THRESHOLD_LIST:
                        key = (k, alpha, th)
                        if results[key] is None and score >= th:
                            results[key] = t

    return results


# ======================
# Stats helpers
# ======================
def init_stats():
    return {
        "total": 0,
        "acc_sum": 0,
        "token_sum": 0,
        "triggered": 0,
    }


def format_stats(stats):
    if stats["total"] == 0:
        return "acc=NA | avg_tokens=NA"
    return (
        f"acc={stats['acc_sum']/stats['total']:.4f} | "
        f"avg_tokens={stats['token_sum']/stats['total']:.1f}"
    )


# ======================
# Core evaluation per group
# ======================
def eval_group(group):
    if len(group) < MIN_STEPS:
        return None

    # token prefix sum (ONCE per group)
    prefix_tokens = []
    total = 0
    for entry in group:
        total += count_tokens(get_step_text(entry))
        prefix_tokens.append(total)

    baseline_acc = int(parse_is_true(group[-1]))
    baseline_tokens = prefix_tokens[-1]

    stop_idx_map = find_multistep_early_stop(group)

    return {
        "group": group,
        "prefix_tokens": prefix_tokens,
        "baseline": (baseline_acc, baseline_tokens),
        "stop_idx_map": stop_idx_map,
    }


# ======================
# Process file
# ======================
def process_file(fpath):
    baseline_stats = init_stats()
    policy_stats = {key: init_stats() for key in [
        (k, alpha, th) for k in K_LIST for alpha in ALPHA_LIST for th in THRESHOLD_LIST
    ]}

    with open(fpath, "r", encoding="utf-8") as f:
        for ln in f:
            try:
                obj = json.loads(ln)
            except Exception:
                continue

            for group in normalize_to_groups(obj):
                out = eval_group(group)
                if out is None:
                    continue

                acc_b, tok_b = out["baseline"]

                # baseline
                baseline_stats["total"] += 1
                baseline_stats["acc_sum"] += acc_b
                baseline_stats["token_sum"] += tok_b

                # each policy
                for key, stop_idx in out["stop_idx_map"].items():
                    s = policy_stats[key]
                    s["total"] += 1

                    if stop_idx is None:
                        # fallback to full
                        s["acc_sum"] += acc_b
                        s["token_sum"] += tok_b
                    else:
                        s["triggered"] += 1
                        s["acc_sum"] += int(parse_is_true(out["group"][stop_idx]))
                        s["token_sum"] += out["prefix_tokens"][stop_idx]

    return baseline_stats, policy_stats


# ======================
# Main
# ======================
def main():
    overall_baseline = init_stats()
    overall_policy = {key: init_stats() for key in [
        (k, alpha, th) for k in K_LIST for alpha in ALPHA_LIST for th in THRESHOLD_LIST
    ]}

    file_idx = 0
    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        file_idx += 1
        b_stats, p_stats = process_file(fpath)

        print(f"\n[{file_idx:04d}] {ds_name} | {model_name}")

        if b_stats["total"] == 0:
            print("  [SKIPPED] no valid groups (all < MIN_STEPS)")
            continue

        print("  baseline (no early stop):", format_stats(b_stats))

        # 输出按 (k, alpha) 分组，threshold 递增
        for k in K_LIST:
            for alpha in ALPHA_LIST:
                print(f"  policy k={k} alpha={alpha}:")
                for th in THRESHOLD_LIST:
                    key = (k, alpha, th)
                    s = p_stats[key]
                    coverage = s["triggered"] / s["total"] if s["total"] > 0 else 0.0
                    print(
                        f"    th={th:.3f} | {format_stats(s)} | coverage={coverage:.3f}"
                    )

        # merge overall (CORRECT)
        overall_baseline["total"] += b_stats["total"]
        overall_baseline["acc_sum"] += b_stats["acc_sum"]
        overall_baseline["token_sum"] += b_stats["token_sum"]

        for key, s in p_stats.items():
            o = overall_policy[key]
            o["total"] += s["total"]
            o["acc_sum"] += s["acc_sum"]
            o["token_sum"] += s["token_sum"]
            o["triggered"] += s["triggered"]

    print("\n=== OVERALL (all datasets & models) ===")
    print("baseline (no early stop):", format_stats(overall_baseline))

    for k in K_LIST:
        for alpha in ALPHA_LIST:
            print(f"overall policy k={k} alpha={alpha}:")
            for th in THRESHOLD_LIST:
                key = (k, alpha, th)
                s = overall_policy[key]
                coverage = s["triggered"] / s["total"] if s["total"] > 0 else 0.0
                print(
                    f"  th={th:.3f} | {format_stats(s)} | coverage={coverage:.3f}"
                )


if __name__ == "__main__":
    main()
