import os
import json
import re
from collections import defaultdict
from transformers import AutoTokenizer

# ================== CONFIG ==================
BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
MIN_STEPS = 3

STOP_INDEX_IS_ONE_BASED = False

TOKENIZER_PATH = "/home/lijiakun25/models/DeepSeek-R1-Distill-Llama-8b"
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, use_fast=True)

# ================== REGEX ==================
PAT_AVGCONF = re.compile(r"^avg_conf_of_last_(\d+)_steps_over_([0-9]*\.?[0-9]+)$")
PAT_OURS = re.compile(
    r"^ans_freq_conf_score_over_([0-9]*\.?[0-9]+)_k(\d+)_alpha([0-9]*\.?[0-9]+)$"
)
PAT_SAMEANS = re.compile(r"^same_answer_for_last_(\d+)_steps$")

# ================== UTILS ==================
def parse_is_true(entry):
    if not isinstance(entry, dict):
        return False
    if entry.get("is_equal") is True:
        return True
    llm = entry.get("llm_judge_equal")
    if isinstance(llm, list) and llm:
        return str(llm[0]).strip().lower() == "true"
    return False

def normalize_to_groups(obj):
    if isinstance(obj, list):
        if obj and isinstance(obj[0], list):
            return obj
        if not obj or isinstance(obj[0], dict):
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

def parse_cfg_key(key):
    m = PAT_OURS.match(key)
    if m:
        thr = to_float(m.group(1))
        k = int(m.group(2))
        alpha = to_float(m.group(3))
        if thr is not None and alpha is not None:
            return ("ACS+CTS (ours)", k, alpha, thr)

    m = PAT_AVGCONF.match(key)
    if m:
        k = int(m.group(1))
        t1 = to_float(m.group(2))
        if t1 is not None:
            return ("CTS-only (avg_conf)", k, t1)

    m = PAT_SAMEANS.match(key)
    if m:
        k = int(m.group(1))
        return ("ACS-only (same_answer)", k)

    return None

# ================== TOKEN COUNT ==================
_TOKEN_CACHE = {}

def get_step_text(entry):
    if not isinstance(entry, dict):
        return ""
    steps = entry.get("actions_from_root", [])
    if not steps:
        return ""
    last = steps[-1]
    return last if isinstance(last, str) else ""

def token_len(text):
    if not text:
        return 0
    if text in _TOKEN_CACHE:
        return _TOKEN_CACHE[text]
    n = len(tokenizer.encode(text, add_special_tokens=False))
    _TOKEN_CACHE[text] = n
    return n

def get_step_tokens(entry):
    return token_len(get_step_text(entry))

def prefix_tokens(group, stop_idx):
    return sum(get_step_tokens(group[i]) for i in range(stop_idx + 1))

# ================== PASS 1 ==================
def pass1_collect_cfgs():
    cfg_set = set()
    meta = {"kept": 0, "skipped_short": 0}

    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        print(f"[pass1] {ds_name} | {model_name}")
        with open(fpath, "r", encoding="utf-8") as f:
            for ln in f:
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                for group in normalize_to_groups(obj):
                    if not group or len(group) < MIN_STEPS:
                        meta["skipped_short"] += 1
                        continue
                    meta["kept"] += 1
                    last = group[-1] if isinstance(group[-1], dict) else {}
                    es = last.get("early_stop_dict", {})
                    if isinstance(es, dict):
                        for key in es.keys():
                            cfg = parse_cfg_key(key)
                            if cfg is not None:
                                cfg_set.add(cfg)
    return sorted(cfg_set, key=str), meta

# ================== PASS 2 ==================
def pass2_eval(cfg_list, meta):
    stats = defaultdict(lambda: {"N": 0, "ok": 0, "tok_sum": 0.0})

    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        print(f"[pass2] {ds_name} | {model_name}")
        with open(fpath, "r", encoding="utf-8") as f:
            for ln in f:
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                for group in normalize_to_groups(obj):
                    if not group or len(group) < MIN_STEPS:
                        continue

                    # full
                    full_entry = group[-1]
                    full_ok = parse_is_true(full_entry)
                    full_tok = prefix_tokens(group, len(group) - 1)

                    # triggered cfgs
                    trig = {}
                    es = full_entry.get("early_stop_dict", {})
                    if isinstance(es, dict):
                        for key, raw_idx in es.items():
                            cfg = parse_cfg_key(key)
                            stop_idx = safe_stop_idx(raw_idx)
                            if cfg and stop_idx is not None and stop_idx < len(group):
                                trig[cfg] = stop_idx

                    for cfg in cfg_list:
                        if cfg in trig:
                            idx = trig[cfg]
                            ok = parse_is_true(group[idx])
                            tok = prefix_tokens(group, idx)
                        else:
                            ok = full_ok
                            tok = full_tok

                        stats[cfg]["N"] += 1
                        stats[cfg]["ok"] += int(ok)
                        stats[cfg]["tok_sum"] += tok

    return stats

# ================== MAIN ==================
def main():
    cfg_list, meta = pass1_collect_cfgs()
    kept = meta["kept"]

    print("\n=== PASS 1 DONE ===")
    print(f"kept={kept} skipped_short={meta['skipped_short']} cfgs={len(cfg_list)}\n")

    stats = pass2_eval(cfg_list, meta)

    print("\n=== Ablation Results (Acc & Tok, fallback-to-full) ===\n")

    def show(cfgs, header):
        print(header)
        for cfg in cfgs:
            st = stats[cfg]
            acc = st["ok"] / st["N"]
            tok = st["tok_sum"] / st["N"]
            assert st["N"] == kept
            print(cfg, f"Acc={acc:.4f}", f"Tok={tok:.1f}")
        print()

    show([c for c in cfg_list if c[0] == "ACS+CTS (ours)"], "[ACS+CTS (ours)]")
    show([c for c in cfg_list if c[0] == "CTS-only (avg_conf)"], "[CTS-only]")
    show([c for c in cfg_list if c[0] == "ACS-only (same_answer)"], "[ACS-only]")

if __name__ == "__main__":
    main()
