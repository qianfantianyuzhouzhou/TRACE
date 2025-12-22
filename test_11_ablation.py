import os
import json
import re
from collections import defaultdict

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
MIN_STEPS = 3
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
PAT_AVGCONF = re.compile(r"^avg_conf_of_last_(\d+)_steps_over_([0-9]*\.?[0-9]+)$")
PAT_OURS    = re.compile(r"^ans_freq_conf_score_over_([0-9]*\.?[0-9]+)_k(\d+)_alpha([0-9]*\.?[0-9]+)$")
PAT_SAMEANS = re.compile(r"^same_answer_for_last_(\d+)_steps$")

def parse_cfg_key(key):
    """
    Return a structured cfg tuple or None.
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

def get_step_tokens(entry):
    """
    TODO: 建议你用真实字段名替换这里。
    """
    if not isinstance(entry, dict):
        return 0
    for k in ("num_tokens", "token_count", "completion_tokens", "output_tokens", "tokens"):
        v = entry.get(k, None)
        if isinstance(v, (int, float)) and v >= 0:
            return int(v)
    txt = entry.get("text", "") or entry.get("response", "") or ""
    if isinstance(txt, str) and txt:
        return max(1, len(txt.split()))
    return 0

def prefix_tokens(group, stop_idx):
    return sum(get_step_tokens(group[i]) for i in range(0, stop_idx + 1))

def update(stat, ok, tok):
    stat["N"] += 1
    stat["ok"] += int(ok)
    stat["tok_sum"] += float(tok)

def iter_groups_all_files():
    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        yield ds_name, model_name, fpath

def pass1_collect_cfgs():
    cfg_set = set()
    meta = {"kept": 0, "skipped_short": 0}
    for ds_name, model_name, fpath in iter_groups_all_files():
        print(f"[pass1] reading {ds_name} | {model_name}")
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
    return cfg_set, meta

def pass2_eval(cfg_list, meta):
    stats = defaultdict(lambda: {"N": 0, "ok": 0, "tok_sum": 0.0})

    for ds_name, model_name, fpath in iter_groups_all_files():
        print(f"[pass2] reading {ds_name} | {model_name}")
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
                    if not group or len(group) < MIN_STEPS:
                        continue

                    # full outcome
                    full_entry = group[-1] if isinstance(group[-1], dict) else None
                    full_ok = parse_is_true(full_entry) if full_entry else False
                    full_tok = prefix_tokens(group, len(group) - 1)

                    # triggered map for this question: cfg -> stop_idx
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

                    # now: for every cfg, if triggered use stop, else fallback full
                    for cfg in cfg_list:
                        if cfg in trig:
                            stop_idx = trig[cfg]
                            stop_entry = group[stop_idx] if isinstance(group[stop_idx], dict) else None
                            stop_ok = parse_is_true(stop_entry) if stop_entry else False
                            stop_tok = prefix_tokens(group, stop_idx)
                            update(stats[cfg], stop_ok, stop_tok)
                        else:
                            update(stats[cfg], full_ok, full_tok)

    # sanity: every cfg should have N == meta["kept"]
    return stats

def main():
    cfg_set, meta = pass1_collect_cfgs()
    cfg_list = sorted(list(cfg_set), key=str)

    print("\n=== pass1 done ===")
    print(f"kept={meta['kept']} skipped_short={meta['skipped_short']} cfgs={len(cfg_list)}\n")

    stats = pass2_eval(cfg_list, meta)

    kept = meta["kept"]
    print("\n=== Ablation (policy-level, fallback-to-full): Acc & Tok ===")
    print(f"kept={kept}\n")

    def acc_tok(st):
        N = st["N"]
        acc = st["ok"] / N if N else 0.0
        tok = st["tok_sum"] / N if N else 0.0
        return acc, tok, N

    # print by method
    ours_cfgs = [cfg for cfg in cfg_list if cfg[0] == "ACS+CTS (ours)"]
    ours_cfgs.sort(key=lambda x: (x[1], x[2], x[3]))  # k, alpha, thr
    if ours_cfgs:
        print("[ACS+CTS (ours)] k, alpha, thr -> Acc, Tok")
        print("k\talpha\tthr\tAcc\tTok")
        for cfg in ours_cfgs:
            _, k, alpha, thr = cfg
            a, t, N = acc_tok(stats[cfg])
            assert N == kept, f"N mismatch for {cfg}: {N} vs {kept}"
            print(f"{k}\t{alpha:.2f}\t{thr:.2f}\t{a:.4f}\t{t:.1f}")
        print()

    cts_cfgs = [cfg for cfg in cfg_list if cfg[0] == "CTS-only (avg_conf)"]
    cts_cfgs.sort(key=lambda x: (x[1], x[2]))  # k, t1
    if cts_cfgs:
        print("[CTS-only (avg_conf)] k, t1 -> Acc, Tok")
        print("k\tt1\tAcc\tTok")
        for cfg in cts_cfgs:
            _, k, t1 = cfg
            a, t, N = acc_tok(stats[cfg])
            assert N == kept, f"N mismatch for {cfg}: {N} vs {kept}"
            print(f"{k}\t{t1:.2f}\t{a:.4f}\t{t:.1f}")
        print()

    acs_cfgs = [cfg for cfg in cfg_list if cfg[0] == "ACS-only (same_answer)"]
    acs_cfgs.sort(key=lambda x: x[1])  # k
    if acs_cfgs:
        print("[ACS-only (same_answer)] k -> Acc, Tok")
        print("k\tAcc\tTok")
        for cfg in acs_cfgs:
            _, k = cfg
            a, t, N = acc_tok(stats[cfg])
            assert N == kept, f"N mismatch for {cfg}: {N} vs {kept}"
            print(f"{k}\t{a:.4f}\t{t:.1f}")
        print()

if __name__ == "__main__":
    main()
