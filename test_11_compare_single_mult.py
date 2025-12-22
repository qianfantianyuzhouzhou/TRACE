import os
import json
from collections import defaultdict
from transformers import AutoTokenizer

# ======================
# Config
# ======================
BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
TOKENIZER_PATH = "/home/lijiakun25/models/Qwen3-8b"   # ← 你填这里
CONF_KEY = "my_confidence"
MIN_STEPS = 3

CONF_THRESHOLDS = [round(x, 3) for x in
                   [0.7 + 0.025 * i for i in range(int((0.9 - 0.7) / 0.025) + 1)]]

# ======================
# Load tokenizer (ONCE)
# ======================
tokenizer = AutoTokenizer.from_pretrained(
    TOKENIZER_PATH,
    use_fast=True
)

# ======================
# Utils
# ======================
def parse_is_true(entry):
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
    # ⚠️ 按你的 json 实际字段名调整
    step_text = entry.get("actions_from_root", "")
    step_text = step_text[-1]
    return step_text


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
            if "nothinking" in model_name or "Qwen3-8b" not in model_name:
                continue

            model_path = os.path.join(ds_path, model_name)
            fpath = os.path.join(model_path, "split_steps.jsonl")
            if os.path.isfile(fpath):
                yield ds_name, model_name, fpath


# ======================
# Core evaluation
# ======================
def eval_group(group):
    """
    return:
      baseline: (acc, tokens)
      first_high_conf_idx: dict[th] -> idx or None
      prefix_tokens: list[int]
    """
    if len(group) < MIN_STEPS:
        return None

    # ---- token prefix sum (ONCE per group) ----
    prefix_tokens = []
    total = 0
    for entry in group:
        total += count_tokens(get_step_text(entry))
        prefix_tokens.append(total)

    baseline_acc = int(parse_is_true(group[-1]))
    baseline_tokens = prefix_tokens[-1]

    # ---- find first idx for each threshold ----
    first_idx = {th: None for th in CONF_THRESHOLDS}

    for i, entry in enumerate(group):
        conf = get_conf(entry)
        if conf is None:
            continue
        for th in CONF_THRESHOLDS:
            if first_idx[th] is None and conf >= th:
                first_idx[th] = i

    return {
        "baseline": (baseline_acc, baseline_tokens),
        "first_idx": first_idx,
        "prefix_tokens": prefix_tokens,
        "group": group
    }


# ======================
# Stats helpers
# ======================
def init_stats():
    return {
        "total": 0,
        "acc_sum": 0,
        "token_sum": 0,
        "triggered": 0
    }


def update_stats(stats, acc, tokens, triggered=None):
    stats["total"] += 1
    stats["acc_sum"] += acc
    stats["token_sum"] += tokens
    if triggered:
        stats["triggered"] += 1


# ======================
# Process file
# ======================
def process_file(fpath):
    baseline_stats = init_stats()
    th_stats = {th: init_stats() for th in CONF_THRESHOLDS}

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

                # ---- baseline ----
                acc_b, tok_b = out["baseline"]
                update_stats(baseline_stats, acc_b, tok_b)

                # ---- early stop ----
                for th in CONF_THRESHOLDS:
                    idx = out["first_idx"][th]
                    if idx is None:
                        # fallback to full
                        update_stats(
                            th_stats[th],
                            acc_b,
                            tok_b,
                            triggered=False
                        )
                    else:
                        acc = int(parse_is_true(out["group"][idx]))
                        tok = out["prefix_tokens"][idx]
                        update_stats(
                            th_stats[th],
                            acc,
                            tok,
                            triggered=True
                        )

    return baseline_stats, th_stats


# ======================
# Formatting
# ======================
def format_stats(stats):
    return (
        f"acc={stats['acc_sum']/stats['total']:.4f} | "
        f"avg_tokens={stats['token_sum']/stats['total']:.1f}"
    )


# ======================
# Main
# ======================
def main():
    overall_baseline = init_stats()
    overall_th = {th: init_stats() for th in CONF_THRESHOLDS}

    file_idx = 0
    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        file_idx += 1
        b_stats, th_stats = process_file(fpath)

        print(f"\n[{file_idx:04d}] {ds_name} | {model_name}")
        print("  baseline:", format_stats(b_stats))

        for th in CONF_THRESHOLDS:
            s = th_stats[th]
            coverage = s["triggered"] / s["total"]
            print(
                f"  th={th:.3f} | "
                f"{format_stats(s)} | "
                f"coverage={coverage:.3f}"
            )

            # merge overall
            update_stats(
                overall_th[th],
                s["acc_sum"],
                s["token_sum"]
            )
            overall_th[th]["triggered"] += s["triggered"]
            overall_th[th]["total"] += s["total"]

        update_stats(
            overall_baseline,
            b_stats["acc_sum"],
            b_stats["token_sum"]
        )
        overall_baseline["total"] += b_stats["total"]

    print("\n=== OVERALL ===")
    print("baseline:", format_stats(overall_baseline))

    for th in CONF_THRESHOLDS:
        s = overall_th[th]
        coverage = s["triggered"] / s["total"]
        print(
            f"th={th:.3f} | "
            f"{format_stats(s)} | "
            f"coverage={coverage:.3f}"
        )


if __name__ == "__main__":
    main()
