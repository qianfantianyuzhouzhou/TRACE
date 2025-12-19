import os
import json
from collections import defaultdict

BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
PREFIX = "step_0_high_conf_over_"


def parse_is_true(entry):
    if "is_equal" in entry and "llm_judge_equal" in entry:
        if entry.get("is_equal") is True:
            return True
        llm = entry.get("llm_judge_equal")
        if isinstance(llm, list) and len(llm) > 0:
            return str(llm[0]).strip().lower() == "true"
        return False
    return False


def iter_split_steps_files(base_dir):
    for ds_name in os.listdir(base_dir):
        if "verify" in ds_name:
            continue
        ds_path = os.path.join(base_dir, ds_name)
        if not os.path.isdir(ds_path):
            continue

        for model_name in os.listdir(ds_path):
            # 新规则：包含 nothinking 且不包含 gemini 才跳过
            if "nothinking" in model_name and "gemini" not in model_name:
                continue

            model_path = os.path.join(ds_path, model_name)
            if not os.path.isdir(model_path):
                continue

            fpath = os.path.join(model_path, "split_steps.jsonl")
            if os.path.isfile(fpath):
                yield ds_name, model_name, fpath


def normalize_to_groups(obj):
    # split_step 内部格式：list[list[dict]]
    if isinstance(obj, list):
        if len(obj) > 0 and isinstance(obj[0], list):
            return obj
        # 若某行是 list[dict]（单样本 steps）
        if len(obj) == 0 or isinstance(obj[0], dict):
            return [obj]
    return []


def extract_threshold_key(key: str) -> str:
    return key[len(PREFIX):]


def process_group(group, agg_all, agg_thr):
    """
    agg_all[(ds, model)]:
      - total_all
      - final_ok_all

    agg_thr[(ds, model, thr)]:
      - n_sub
      - final_ok_sub
      - es_ok_sub   (早停一致率：early_stop_is_true == final_is_true)
    """
    if not group or not isinstance(group[-1], dict):
        return

    final_is_true = parse_is_true(group[-1])

    # 全体统计
    agg_all["total_all"] += 1
    if final_is_true:
        agg_all["final_ok_all"] += 1

    early_stop_dict = group[-1].get("early_stop_dict") or {}
    if not isinstance(early_stop_dict, dict) or not early_stop_dict:
        return

    # 对每个阈值 key 单独统计（同一条样本可能多个阈值都触发，就分别记入各自子集）
    for key, step in early_stop_dict.items():
        if not isinstance(key, str) or not key.startswith(PREFIX):
            continue
        try:
            step = int(step)
        except Exception:
            continue
        if step < 0:
            continue
        if step >= len(group) or not isinstance(group[step], dict):
            continue

        thr = extract_threshold_key(key)
        early_stop_is_true = parse_is_true(group[step])
        es_ok = (early_stop_is_true == final_is_true)

        s = agg_thr[thr]
        s["n_sub"] += 1
        if final_is_true:
            s["final_ok_sub"] += 1
        if es_ok:
            s["es_ok_sub"] += 1


def process_file(ds_name, model_name, fpath, per_ds_model_all, per_ds_model_thr):
    """
    per_ds_model_all[(ds, model)] = {"total_all":..., "final_ok_all":...}
    per_ds_model_thr[(ds, model)][thr] = {"n_sub":..., "final_ok_sub":..., "es_ok_sub":...}
    """
    key = (ds_name, model_name)
    if key not in per_ds_model_all:
        per_ds_model_all[key] = {"total_all": 0, "final_ok_all": 0}
    if key not in per_ds_model_thr:
        per_ds_model_thr[key] = defaultdict(lambda: {"n_sub": 0, "final_ok_sub": 0, "es_ok_sub": 0})

    with open(fpath, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if not lines:
        return

    # 单行大 JSON（list[list[dict]]）
    if len(lines) == 1:
        try:
            obj = json.loads(lines[0])
            for group in normalize_to_groups(obj):
                process_group(group, per_ds_model_all[key], per_ds_model_thr[key])
            return
        except Exception:
            pass

    # jsonl：每行一个样本（list[dict]）或一行里多样本（list[list[dict]]）
    for ln in lines:
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        for group in normalize_to_groups(obj):
            process_group(group, per_ds_model_all[key], per_ds_model_thr[key])


def main():
    per_ds_model_all = {}
    per_ds_model_thr = {}

    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        process_file(ds_name, model_name, fpath, per_ds_model_all, per_ds_model_thr)

    # 统计有哪些阈值，保证输出列一致
    all_thrs = set()
    for k, thr_map in per_ds_model_thr.items():
        all_thrs.update(thr_map.keys())
    thrs_sorted = sorted(all_thrs, key=lambda t: float(t) if t else -1)

    # 输出
    print("=== Per (dataset, model) ===")
    for (ds, model) in sorted(per_ds_model_all.keys(), key=lambda x: (x[0], x[1])):
        all_s = per_ds_model_all[(ds, model)]
        total_all = all_s["total_all"]
        final_acc_all = all_s["final_ok_all"] / total_all if total_all else 0.0

        print(f"\n{ds:22s} | {model:30s} | total={total_all:6d} | final_acc_all={final_acc_all:.4f}")

        thr_map = per_ds_model_thr.get((ds, model), {})
        for thr in thrs_sorted:
            s = thr_map.get(thr, {"n_sub": 0, "final_ok_sub": 0, "es_ok_sub": 0})
            n_sub = s["n_sub"]
            if n_sub == 0:
                continue
            final_acc_sub = s["final_ok_sub"] / n_sub
            coverage = n_sub / total_all if total_all else 0.0
            es_acc_sub = s["es_ok_sub"] / n_sub  # 可删

            print(f"  thr={thr:6s} | n_sub={n_sub:6d} | coverage={coverage:.4f} | final_acc_sub={final_acc_sub:.4f} | es_acc_sub={es_acc_sub:.4f}")

    # overall（按阈值）
    overall_all_total = 0
    overall_all_final_ok = 0
    overall_thr = defaultdict(lambda: {"n_sub": 0, "final_ok_sub": 0, "es_ok_sub": 0})

    for (ds, model), all_s in per_ds_model_all.items():
        overall_all_total += all_s["total_all"]
        overall_all_final_ok += all_s["final_ok_all"]

        thr_map = per_ds_model_thr.get((ds, model), {})
        for thr, s in thr_map.items():
            overall_thr[thr]["n_sub"] += s["n_sub"]
            overall_thr[thr]["final_ok_sub"] += s["final_ok_sub"]
            overall_thr[thr]["es_ok_sub"] += s["es_ok_sub"]

    overall_final_acc_all = overall_all_final_ok / overall_all_total if overall_all_total else 0.0
    print("\n=== Overall ===")
    print(f"ALL | total={overall_all_total} | final_acc_all={overall_final_acc_all:.4f}")

    for thr in thrs_sorted:
        s = overall_thr.get(thr)
        if not s or s["n_sub"] == 0:
            continue
        n_sub = s["n_sub"]
        final_acc_sub = s["final_ok_sub"] / n_sub
        coverage = n_sub / overall_all_total if overall_all_total else 0.0
        es_acc_sub = s["es_ok_sub"] / n_sub  # 可删
        print(f"thr={thr:6s} | n_sub={n_sub:7d} | coverage={coverage:.4f} | final_acc_sub={final_acc_sub:.4f} | es_acc_sub={es_acc_sub:.4f}")


if __name__ == "__main__":
    main()
