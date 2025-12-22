import os
import json
import re
from collections import defaultdict

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
MIN_STEPS = 3

# 如果 early_stop_dict 记录的是 1-based step index，把这个改 True
STOP_INDEX_IS_ONE_BASED = False

def parse_is_true(entry):
    if "is_equal" in entry and "llm_judge_equal" in entry:
        if entry.get("is_equal") is True:
            return True
        llm = entry.get("llm_judge_equal")
        if isinstance(llm, list) and len(llm) > 0:
            return str(llm[0]).strip().lower() == "true"
        return False
    return False

def normalize_to_groups(obj):
    if isinstance(obj, list):
        if len(obj) > 0 and isinstance(obj[0], list):
            return obj
        if len(obj) == 0 or isinstance(obj[0], dict):
            return [obj]
    return []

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

def safe_stop_idx(raw_idx):
    try:
        idx = int(raw_idx)
    except Exception:
        return None
    if STOP_INDEX_IS_ONE_BASED:
        idx -= 1
    return idx if idx >= 0 else None

def to_float(x):
    try:
        return float(x)
    except Exception:
        return None

# ---------- key patterns ----------
# CTS-only: avg_conf_of_last_{k}_steps_over_{t1}
PAT_AVGCONF = re.compile(r"^avg_conf_of_last_(\d+)_steps_over_([0-9]*\.?[0-9]+)$")

# ours: ans_freq_conf_score_over_{threshold}_k{k}_alpha{alpha}
# 允许 threshold/alpha 里有小数
PAT_OURS = re.compile(
    r"^ans_freq_conf_score_over_([0-9]*\.?[0-9]+)_k(\d+)_alpha([0-9]*\.?[0-9]+)$"
)

# ACS-only: same_answer_for_last_{k}_steps
PAT_SAMEANS = re.compile(r"^same_answer_for_last_(\d+)_steps$")


def update_stat(stat, is_correct, stop_idx):
    stat["n"] += 1
    stat["ok"] += int(is_correct)
    stat["stop_sum"] += (stop_idx if stop_idx is not None else 0)

def process_group(group, agg):
    if not group or len(group) < MIN_STEPS:
        agg["_meta"]["skipped_short"] += 1
        return
    agg["_meta"]["kept"] += 1

    last = group[-1]
    if not isinstance(last, dict):
        return
    es = last.get("early_stop_dict", None)
    if not isinstance(es, dict):
        return

    # coverage: 每道题每个 config 只能算一次触发
    seen_keys_this_q = set()

    for key, raw_idx in es.items():
        stop_idx = safe_stop_idx(raw_idx)
        if stop_idx is None or stop_idx >= len(group):
            continue

        entry = group[stop_idx]
        if not isinstance(entry, dict):
            continue
        is_correct = parse_is_true(entry)

        m = PAT_OURS.match(key)
        if m:
            thr = to_float(m.group(1))
            k = int(m.group(2))
            alpha = to_float(m.group(3))
            if thr is None or alpha is None:
                continue
            cfg = ("ACS+CTS (ours)", k, alpha, thr)

        else:
            m = PAT_AVGCONF.match(key)
            if m:
                k = int(m.group(1))
                t1 = to_float(m.group(2))
                if t1 is None:
                    continue
                cfg = ("CTS-only (avg_conf)", k, t1)

            else:
                m = PAT_SAMEANS.match(key)
                if m:
                    k = int(m.group(1))
                    cfg = ("ACS-only (same_answer)", k)
                else:
                    continue

        # accuracy stats
        update_stat(agg["stats"][cfg], is_correct, stop_idx)

        # coverage stats
        if cfg not in seen_keys_this_q:
            agg["coverage"][cfg] += 1
            seen_keys_this_q.add(cfg)


def main():
    agg = {
        "_meta": {"kept": 0, "skipped_short": 0},
        "stats": defaultdict(lambda: {"n": 0, "ok": 0, "stop_sum": 0}),
        "coverage": defaultdict(int),
    }

    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        print(f"reading {ds_name} | {model_name}")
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
                    process_group(group, agg)

    kept = agg["_meta"]["kept"]
    print("\n=== Ablation results (early-exit correctness at stop step) ===")
    print(f"kept={kept} skipped_short={agg['_meta']['skipped_short']}\n")

    # ---- pretty print by method ----
    # ours
    ours_cfgs = [cfg for cfg in agg["stats"].keys() if cfg[0] == "ACS+CTS (ours)"]
    ours_cfgs.sort(key=lambda x: (x[1], x[2], x[3]))  # k, alpha, thr

    if ours_cfgs:
        print("[ACS+CTS (ours)] (k, alpha, threshold) -> acc / count / coverage / mean_stop_step")
        print("k\talpha\tthr\tcount\tacc\tcoverage\tmean_stop")
        for cfg in ours_cfgs:
            _, k, alpha, thr = cfg
            st = agg["stats"][cfg]
            n = st["n"]
            ok = st["ok"]
            acc = ok / n if n else 0.0
            cov = agg["coverage"][cfg] / kept if kept else 0.0
            mean_stop = st["stop_sum"] / n if n else 0.0
            print(f"{k}\t{alpha:.2f}\t{thr:.2f}\t{n}\t{acc:.4f}\t{cov:.4f}\t{mean_stop:.2f}")
        print()

    # cts-only
    cts_cfgs = [cfg for cfg in agg["stats"].keys() if cfg[0] == "CTS-only (avg_conf)"]
    cts_cfgs.sort(key=lambda x: (x[1], x[2]))  # k, t1
    if cts_cfgs:
        print("[CTS-only (avg_conf)] (k, t1) -> acc / count / coverage / mean_stop_step")
        print("k\tt1\tcount\tacc\tcoverage\tmean_stop")
        for cfg in cts_cfgs:
            _, k, t1 = cfg
            st = agg["stats"][cfg]
            n = st["n"]
            ok = st["ok"]
            acc = ok / n if n else 0.0
            cov = agg["coverage"][cfg] / kept if kept else 0.0
            mean_stop = st["stop_sum"] / n if n else 0.0
            print(f"{k}\t{t1:.2f}\t{n}\t{acc:.4f}\t{cov:.4f}\t{mean_stop:.2f}")
        print()

    # acs-only
    acs_cfgs = [cfg for cfg in agg["stats"].keys() if cfg[0] == "ACS-only (same_answer)"]
    acs_cfgs.sort(key=lambda x: x[1])  # k
    if acs_cfgs:
        print("[ACS-only (same_answer)] (k) -> acc / count / coverage / mean_stop_step")
        print("k\tcount\tacc\tcoverage\tmean_stop")
        for cfg in acs_cfgs:
            _, k = cfg
            st = agg["stats"][cfg]
            n = st["n"]
            ok = st["ok"]
            acc = ok / n if n else 0.0
            cov = agg["coverage"][cfg] / kept if kept else 0.0
            mean_stop = st["stop_sum"] / n if n else 0.0
            print(f"{k}\t{n}\t{acc:.4f}\t{cov:.4f}\t{mean_stop:.2f}")
        print()

if __name__ == "__main__":
    main()
