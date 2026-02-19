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

CONF_THRESHOLDS = [
    round(0.7 + 0.025 * i, 3)
    for i in range(int((0.9 - 0.7) / 0.025) + 1)
]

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
    steps = entry.get("actions_from_root", [])
    if not steps:
        return ""
    return steps[-1]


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
# Oracle: first correct
# ======================
def find_first_correct_idx(group):
    """
    返回第一个 parse_is_true == True 的 step index
    若从未出现正确，返回 None
    """
    for i, entry in enumerate(group):
        if parse_is_true(entry):
            return i
    return None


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
            if "nothinking" in model_name or "Qwen3-4b" not in model_name:
                continue

            model_path = os.path.join(ds_path, model_name)
            fpath = os.path.join(model_path, "split_steps.jsonl")
            if os.path.isfile(fpath):
                yield ds_name, model_name, fpath


# ======================
# Core evaluation
# ======================
def eval_group(group):
    if len(group) < MIN_STEPS:
        return None

    # ---- token prefix sum (ONCE per group) ----
    prefix_tokens = []
    total = 0
    for entry in group:
        total += count_tokens(get_step_text(entry))
        prefix_tokens.append(total)

    # ---- baseline ----
    baseline_acc = int(parse_is_true(group[-1]))
    baseline_tokens = prefix_tokens[-1]

    # ---- oracle (first correct) ----
    oracle_idx = find_first_correct_idx(group)
    if oracle_idx is None:
        oracle_acc = baseline_acc
        oracle_tokens = baseline_tokens
    else:
        oracle_acc = 1
        oracle_tokens = prefix_tokens[oracle_idx]

    # ---- single-step confidence early stop ----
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
        "oracle": (oracle_acc, oracle_tokens),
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


def format_stats(stats):
    if stats["total"] == 0:
        return "acc=NA | avg_tokens=NA"
    return (
        f"acc={stats['acc_sum']/stats['total']:.4f} | "
        f"avg_tokens={stats['token_sum']/stats['total']:.1f}"
    )


# ======================
# Process file
# ======================
def process_file(fpath):
    baseline_stats = init_stats()
    oracle_stats = init_stats()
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

                acc_b, tok_b = out["baseline"]
                acc_o, tok_o = out["oracle"]

                # ---- baseline ----
                baseline_stats["total"] += 1
                baseline_stats["acc_sum"] += acc_b
                baseline_stats["token_sum"] += tok_b

                # ---- oracle ----
                oracle_stats["total"] += 1
                oracle_stats["acc_sum"] += acc_o
                oracle_stats["token_sum"] += tok_o

                # ---- early stop ----
                for th in CONF_THRESHOLDS:
                    idx = out["first_idx"][th]
                    s = th_stats[th]
                    s["total"] += 1

                    if idx is None:
                        s["acc_sum"] += acc_b
                        s["token_sum"] += tok_b
                    else:
                        s["triggered"] += 1
                        s["acc_sum"] += int(parse_is_true(out["group"][idx]))
                        s["token_sum"] += out["prefix_tokens"][idx]

    return baseline_stats, oracle_stats, th_stats


# ======================
# Main
# ======================
def main():
    overall_baseline = init_stats()
    overall_oracle = init_stats()
    overall_th = {th: init_stats() for th in CONF_THRESHOLDS}

    file_idx = 0
    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        file_idx += 1
        b_stats, o_stats, th_stats = process_file(fpath)

        print(f"\n[{file_idx:04d}] {ds_name} | {model_name}")

        if b_stats["total"] == 0:
            print("  [SKIPPED] no valid groups (all < MIN_STEPS)")
            continue

        print("  baseline:", format_stats(b_stats))
        print("  oracle  :", format_stats(o_stats))

        for th in CONF_THRESHOLDS:
            s = th_stats[th]
            coverage = s["triggered"] / s["total"] if s["total"] > 0 else 0.0
            print(
                f"  th={th:.3f} | "
                f"{format_stats(s)} | "
                f"coverage={coverage:.3f}"
            )

            # ---- merge overall ----
            overall_th[th]["total"] += s["total"]
            overall_th[th]["acc_sum"] += s["acc_sum"]
            overall_th[th]["token_sum"] += s["token_sum"]
            overall_th[th]["triggered"] += s["triggered"]

        overall_baseline["total"] += b_stats["total"]
        overall_baseline["acc_sum"] += b_stats["acc_sum"]
        overall_baseline["token_sum"] += b_stats["token_sum"]

        overall_oracle["total"] += o_stats["total"]
        overall_oracle["acc_sum"] += o_stats["acc_sum"]
        overall_oracle["token_sum"] += o_stats["token_sum"]

    print("\n=== OVERALL (all datasets & models) ===")
    print("baseline:", format_stats(overall_baseline))
    print("oracle  :", format_stats(overall_oracle))

    for th in CONF_THRESHOLDS:
        s = overall_th[th]
        coverage = s["triggered"] / s["total"] if s["total"] > 0 else 0.0
        print(
            f"th={th:.3f} | "
            f"{format_stats(s)} | "
            f"coverage={coverage:.3f}"
        )


if __name__ == "__main__":
    main()
