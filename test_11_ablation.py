import os
import json
import re
from collections import defaultdict
from transformers import AutoTokenizer

# ================== CONFIG ==================
BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
MIN_STEPS = 3

# If early_stop_dict stores 1-based indices, set True.
STOP_INDEX_IS_ONE_BASED = False

TOKENIZER_PATH = "/home/lijiakun25/models/Qwen3-8b"
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, use_fast=True)

# ================== PATTERNS ==================
# CTS-only: avg_conf_of_last_{k}_steps_over_{t1}
PAT_AVGCONF = re.compile(r"^avg_conf_of_last_(\d+)_steps_over_([0-9]*\.?[0-9]+)$")

# ours: ans_freq_conf_score_over_{threshold}_k{k}_alpha{alpha}
PAT_OURS = re.compile(
    r"^ans_freq_conf_score_over_([0-9]*\.?[0-9]+)_k(\d+)_alpha([0-9]*\.?[0-9]+)$"
)

# ACS-only: same_answer_for_last_{k}_steps
PAT_SAMEANS = re.compile(r"^same_answer_for_last_(\d+)_steps$")

# ================== BASIC UTILS ==================
def to_float(x):
    try:
        return float(x)
    except Exception:
        return None

def safe_stop_idx(raw_idx):
    try:
        idx = int(raw_idx)
    except Exception:
        return None
    if STOP_INDEX_IS_ONE_BASED:
        idx -= 1
    return idx if idx >= 0 else None

def normalize_to_groups(obj):
    if isinstance(obj, list):
        if obj and isinstance(obj[0], list):
            return obj
        if (not obj) or isinstance(obj[0], dict):
            return [obj]
    return []

def parse_is_true(entry):
    """
    Treat correctness as:
      - is_equal == True OR
      - llm_judge_equal[0] == "true"
    """
    if not isinstance(entry, dict):
        return False
    if entry.get("is_equal") is True:
        return True
    llm = entry.get("llm_judge_equal")
    if isinstance(llm, list) and llm:
        return str(llm[0]).strip().lower() == "true"
    return False

def iter_split_steps_files(base_dir):
    """
    Iterate split_steps.jsonl under:
      BASE_DIR/<dataset>/<model>/split_steps.jsonl

    Keep your current filter:
      - skip verify/gpqa
      - skip nothinking
      - keep model_name containing "lama"
    """
    for ds_name in os.listdir(base_dir):
        if "verify" in ds_name or "gpqa" in ds_name:
            continue
        ds_path = os.path.join(base_dir, ds_name)
        if not os.path.isdir(ds_path):
            continue

        for model_name in os.listdir(ds_path):
            if "nothinking" in model_name and "gemini" not in model_name:
                continue
            if "gemini" not in model_name:
                continue
            model_path = os.path.join(ds_path, model_name)
            if not os.path.isdir(model_path):
                continue
            fpath = os.path.join(model_path, "split_steps.jsonl")
            if os.path.isfile(fpath):
                yield ds_name, model_name, fpath

# ================== CFG PARSING ==================
def parse_cfg_key(key):
    """
    Return a canonical cfg tuple, or None.
    """
    m = PAT_OURS.match(key)
    if m:
        thr = to_float(m.group(1))
        k = int(m.group(2))
        alpha = to_float(m.group(3))
        if thr is None or alpha is None:
            return None
        return ("ACS+CTS (ours)", k, alpha, thr)

    m = PAT_AVGCONF.match(key)
    if m:
        k = int(m.group(1))
        t1 = to_float(m.group(2))
        if t1 is None:
            return None
        return ("CTS-only (avg_conf)", k, t1)

    m = PAT_SAMEANS.match(key)
    if m:
        k = int(m.group(1))
        return ("ACS-only (same_answer)", k)

    return None

# ================== TOKEN COUNT (AS YOU DEFINED) ==================
_TOKEN_CACHE = {}

def get_step_text(entry):
    """
    step text = entry["actions_from_root"][-1]
    """
    if not isinstance(entry, dict):
        return ""
    steps = entry.get("actions_from_root", [])
    if not steps:
        return ""
    last = steps[-1]
    return last if isinstance(last, str) else ""

def token_len(text: str) -> int:
    """
    token length via tokenizer.encode(..., add_special_tokens=False)
    cached by text
    """
    if not text:
        return 0
    v = _TOKEN_CACHE.get(text)
    if v is not None:
        return v
    n = len(tokenizer.encode(text, add_special_tokens=False))
    _TOKEN_CACHE[text] = n
    return n

def get_step_tokens(entry) -> int:
    return token_len(get_step_text(entry))

def prefix_tokens(group, stop_idx) -> int:
    """
    total tokens from step 0..stop_idx
    """
    s = 0
    for i in range(stop_idx + 1):
        s += get_step_tokens(group[i])
    return s

# ================== PASS 1: collect all cfgs + kept counts ==================
def pass1_collect_cfgs_and_kept():
    cfg_set = set()
    meta = {
        "kept": 0,
        "skipped_short": 0,
        "kept_by_ds": defaultdict(int),
        "skipped_by_ds": defaultdict(int),
    }

    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        print(f"[pass1] {ds_name} | {model_name}")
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
                    if (not group) or (len(group) < MIN_STEPS):
                        meta["skipped_short"] += 1
                        meta["skipped_by_ds"][ds_name] += 1
                        continue

                    meta["kept"] += 1
                    meta["kept_by_ds"][ds_name] += 1

                    last = group[-1] if isinstance(group[-1], dict) else {}
                    es = last.get("early_stop_dict", {})
                    if isinstance(es, dict):
                        for key in es.keys():
                            cfg = parse_cfg_key(key)
                            if cfg is not None:
                                cfg_set.add(cfg)

    cfg_list = sorted(list(cfg_set), key=str)
    return cfg_list, meta

# ================== PASS 2: evaluate each cfg as a full policy (fallback-to-full) ==================
def pass2_eval(cfg_list, meta):
    # overall stats: cfg -> {N, ok, tok_sum}
    overall = defaultdict(lambda: {"N": 0, "ok": 0, "tok_sum": 0.0})
    # per dataset stats: ds -> cfg -> {N, ok, tok_sum}
    by_ds = defaultdict(lambda: defaultdict(lambda: {"N": 0, "ok": 0, "tok_sum": 0.0}))

    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        print(f"[pass2] {ds_name} | {model_name}")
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
                    if (not group) or (len(group) < MIN_STEPS):
                        continue

                    # full outcome (fallback)
                    full_entry = group[-1] if isinstance(group[-1], dict) else None
                    full_ok = parse_is_true(full_entry) if full_entry else False
                    full_tok = prefix_tokens(group, len(group) - 1)

                    # triggered mapping: cfg -> stop_idx
                    trig = {}
                    last = group[-1] if isinstance(group[-1], dict) else {}
                    es = last.get("early_stop_dict", {})
                    if isinstance(es, dict):
                        for key, raw_idx in es.items():
                            cfg = parse_cfg_key(key)
                            if cfg is None:
                                continue
                            stop_idx = safe_stop_idx(raw_idx)
                            if stop_idx is None or stop_idx >= len(group):
                                continue
                            trig[cfg] = stop_idx

                    # evaluate every cfg on this question
                    for cfg in cfg_list:
                        if cfg in trig:
                            idx = trig[cfg]
                            stop_entry = group[idx] if isinstance(group[idx], dict) else None
                            ok = parse_is_true(stop_entry) if stop_entry else False
                            tok = prefix_tokens(group, idx)
                        else:
                            ok = full_ok
                            tok = full_tok

                        overall[cfg]["N"] += 1
                        overall[cfg]["ok"] += int(ok)
                        overall[cfg]["tok_sum"] += float(tok)

                        by_ds[ds_name][cfg]["N"] += 1
                        by_ds[ds_name][cfg]["ok"] += int(ok)
                        by_ds[ds_name][cfg]["tok_sum"] += float(tok)

    return overall, by_ds

# ================== PRINTING ==================
def cfg_to_str(cfg):
    if cfg[0] == "ACS+CTS (ours)":
        _, k, alpha, thr = cfg
        return f"ours  k={k} alpha={alpha:.2f} thr={thr:.2f}"
    if cfg[0] == "CTS-only (avg_conf)":
        _, k, t1 = cfg
        return f"cts   k={k} t1={t1:.2f}"
    if cfg[0] == "ACS-only (same_answer)":
        _, k = cfg
        return f"acs   k={k}"
    return str(cfg)

def print_block(title, cfgs, stats_map, expected_N=None):
    print(title)
    if not cfgs:
        print("(none)\n")
        return
    print("cfg\tAcc\tTok\tN")
    for cfg in cfgs:
        st = stats_map.get(cfg, {"N": 0, "ok": 0, "tok_sum": 0.0})
        N = st["N"]
        acc = st["ok"] / N if N else 0.0
        tok = st["tok_sum"] / N if N else 0.0
        if expected_N is not None and N != expected_N:
            # keep going but warn
            print(f"[WARN] N mismatch for {cfg_to_str(cfg)}: N={N} expected={expected_N}")
        print(f"{cfg_to_str(cfg)}\t{acc:.4f}\t{tok:.1f}\t{N}")
    print()

# ================== MAIN ==================
def main():
    cfg_list, meta = pass1_collect_cfgs_and_kept()
    kept = meta["kept"]

    print("\n=== PASS 1 DONE ===")
    print(f"kept={kept} skipped_short={meta['skipped_short']} cfgs={len(cfg_list)}")
    print("kept_by_ds:")
    for ds in sorted(meta["kept_by_ds"].keys()):
        print(f"  {ds}: {meta['kept_by_ds'][ds]}")
    print()

    overall, by_ds = pass2_eval(cfg_list, meta)

    # sort cfgs by type
    ours_cfgs = [c for c in cfg_list if c[0] == "ACS+CTS (ours)"]
    ours_cfgs.sort(key=lambda x: (x[1], x[2], x[3]))  # k, alpha, thr

    cts_cfgs = [c for c in cfg_list if c[0] == "CTS-only (avg_conf)"]
    cts_cfgs.sort(key=lambda x: (x[1], x[2]))  # k, t1

    acs_cfgs = [c for c in cfg_list if c[0] == "ACS-only (same_answer)"]
    acs_cfgs.sort(key=lambda x: x[1])  # k

    # ===== overall output =====
    print("\n================ OVERALL (ALL DATASETS) ================\n")
    print(f"Expected N per cfg = {kept}\n")
    print_block("[ACS+CTS (ours)]", ours_cfgs, overall, expected_N=kept)
    print_block("[CTS-only (avg_conf)]", cts_cfgs, overall, expected_N=kept)
    print_block("[ACS-only (same_answer)]", acs_cfgs, overall, expected_N=kept)

    # ===== per-dataset output =====
    print("\n================ PER-DATASET ================\n")
    for ds_name in sorted(by_ds.keys()):
        kept_ds = meta["kept_by_ds"][ds_name]
        print(f"--- {ds_name} (Expected N per cfg = {kept_ds}) ---\n")
        ds_stats = by_ds[ds_name]
        print_block("[ACS+CTS (ours)]", ours_cfgs, ds_stats, expected_N=kept_ds)
        print_block("[CTS-only (avg_conf)]", cts_cfgs, ds_stats, expected_N=kept_ds)
        print_block("[ACS-only (same_answer)]", acs_cfgs, ds_stats, expected_N=kept_ds)

if __name__ == "__main__":
    main()
