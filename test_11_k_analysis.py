import os
import json
import re
from collections import defaultdict

# ================== CONFIG ==================
BASE_DIR = "/home/lijiakun25/math-inference/llm_output"

# 文件相对路径
REL_PATH = os.path.join("conf_analysis", "early_stop_diff_strategy_detailed.jsonl")

# ================== PATTERN ==================
PAT_OURS = re.compile(
    r"^ans_freq_conf_score_over_([0-9]*\.?[0-9]+)_k(\d+)_alpha([0-9]*\.?[0-9]+)$"
)

# ================== UTILS ==================
def to_float(x):
    try:
        return float(x)
    except Exception:
        return None

def iter_analysis_files(base_dir: str):
    """
    Iterate BASE_DIR/<dataset>/<model>/conf_analysis/early_stop_diff_strategy_detailed.jsonl
    Skip *verify* datasets (按你之前习惯).
    """
    for ds_name in sorted(os.listdir(base_dir)):
        if "verify" in ds_name:
            continue
        ds_path = os.path.join(base_dir, ds_name)
        if not os.path.isdir(ds_path):
            continue

        for model_name in sorted(os.listdir(ds_path)):
            if "nothink" in model_name and "gemini" not in model_name:
                continue
            if "Qwen3-4" not in model_name:
                continue
            model_path = os.path.join(ds_path, model_name)
            if not os.path.isdir(model_path):
                continue

            fpath = os.path.join(model_path, REL_PATH)
            if os.path.isfile(fpath):
                yield ds_name, model_name, fpath

def parse_ours_key(key: str):
    """
    Return (k, alpha, thr) if match PAT_OURS else None.
    """
    if not isinstance(key, str):
        return None
    m = PAT_OURS.match(key.strip())
    if not m:
        return None
    thr = to_float(m.group(1))
    k = int(m.group(2))
    alpha = to_float(m.group(3))
    if thr is None or alpha is None:
        return None
    return k, alpha, thr

# ================== MAIN LOGIC ==================
def main():
    # results[dataset][model][k] = list of records
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    total_lines = 0
    matched = 0

    for ds_name, model_name, fpath in iter_analysis_files(BASE_DIR):
        print(f"[Read] {ds_name} | {model_name} | {fpath}")
        with open(fpath, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                total_lines += 1

                try:
                    obj = json.loads(ln)
                except Exception:
                    continue

                key = obj.get("key")
                parsed = parse_ours_key(key)
                if parsed is None:
                    continue

                matched += 1
                k, alpha, thr = parsed

                # 你关心的字段：尽量都保留（不存在就 None）
                rec = {
                    "key": key,
                    "k": k,
                    "alpha": alpha,
                    "thr": thr,
                    "total_early_stops": obj.get("total_early_stops"),
                    "total_acc": obj.get("total_acc"),
                    "correct_drop_rate": obj.get("correct_drop_rate"),
                    "total_steps": obj.get("total_steps"),
                    "avg_token_count": obj.get("avg_token_count"),
                    "early_stop_recall": obj.get("early_stop_recall"),
                    "all_acc": obj.get("all_acc"),
                    "all_steps": obj.get("all_steps"),
                    "all_avg_token_count": obj.get("all_avg_token_count"),
                }
                results[ds_name][model_name][k].append(rec)

    print("\n================ SUMMARY ================\n")
    print(f"Total lines read: {total_lines}")
    print(f"Matched PAT_OURS: {matched}\n")

    # ===== 输出：按 dataset -> model -> k 排序打印 =====
    for ds_name in sorted(results.keys()):
        print(f"========== Dataset: {ds_name} ==========")
        for model_name in sorted(results[ds_name].keys()):
            print(f"--- Model: {model_name} ---")
            ks = sorted(results[ds_name][model_name].keys())
            for k in ks:
                recs = results[ds_name][model_name][k]
                print(f"  [k={k}] count={len(recs)}")
                # 为了可读性：按 alpha, thr 排序
                recs_sorted = sorted(recs, key=lambda r: (r["alpha"], r["thr"]))
                for r in recs_sorted:
                    # 你要“先输出结果”，这里打印核心指标；需要更多字段再加
                    print(
                        f"    alpha={r['alpha']:.3f} thr={r['thr']:.3f} | "
                        f"total_acc={r['total_acc']} all_acc={r['all_acc']} | "
                        f"avg_tok={r['avg_token_count']} all_avg_tok={r['all_avg_token_count']} | "
                        f"early_stops={r['total_early_stops']} recall={r['early_stop_recall']} drop={r['correct_drop_rate']}"
                    )
            print()
        print()

if __name__ == "__main__":
    main()
