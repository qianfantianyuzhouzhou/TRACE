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
            if "gemini" not in model_name:
                continue
            if "nothinking" in model_name and "gemini" not in model_name:
                continue

            model_path = os.path.join(ds_path, model_name)
            if not os.path.isdir(model_path):
                continue

            fpath = os.path.join(model_path, "split_steps.jsonl")
            if os.path.isfile(fpath):
                yield ds_name, model_name, fpath


def normalize_to_groups(obj):
    if isinstance(obj, list):
        if len(obj) > 0 and isinstance(obj[0], list):
            return obj
        if len(obj) == 0 or isinstance(obj[0], dict):
            return [obj]
    return []


def extract_threshold_key(key: str) -> str:
    return key[len(PREFIX):]


def process_group(group, bump_fn):
    if not group or not isinstance(group[-1], dict):
        return

    early_stop_dict = group[-1].get("early_stop_dict") or {}
    if not isinstance(early_stop_dict, dict) or not early_stop_dict:
        return

    final_is_true = parse_is_true(group[-1])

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

        # 早停正确：早停判断 == 最终判断
        es_ok = (early_stop_is_true == final_is_true)

        bump_fn(thr, es_ok, final_is_true)


def process_file(ds_name, model_name, fpath, stats):
    """
    stats[(ds, model, thr)] = {
        "es_total": 触发该阈值早停的样本数
        "es_ok":    早停正确（与最终一致）样本数
        "final_ok": 最终正确样本数（同样是在触发该阈值早停的样本里统计）
    }
    """
    def bump(thr, es_ok, final_ok):
        s = stats[(ds_name, model_name, thr)]
        s["es_total"] += 1
        if es_ok:
            s["es_ok"] += 1
        if final_ok:
            s["final_ok"] += 1

    with open(fpath, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if not lines:
        return

    # 单行大 JSON
    if len(lines) == 1:
        try:
            obj = json.loads(lines[0])
            for group in normalize_to_groups(obj):
                process_group(group, bump)
            return
        except Exception:
            pass

    # jsonl
    for ln in lines:
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        for group in normalize_to_groups(obj):
            process_group(group, bump)


def main():
    stats = defaultdict(lambda: {"es_total": 0, "es_ok": 0, "final_ok": 0})

    for ds_name, model_name, fpath in iter_split_steps_files(BASE_DIR):
        process_file(ds_name, model_name, fpath, stats)

    # overall by threshold
    overall = defaultdict(lambda: {"es_total": 0, "es_ok": 0, "final_ok": 0})
    for (ds, model, thr), s in stats.items():
        overall[thr]["es_total"] += s["es_total"]
        overall[thr]["es_ok"] += s["es_ok"]
        overall[thr]["final_ok"] += s["final_ok"]

    print("=== Per (dataset, model, threshold) ===")
    for (ds, model, thr) in sorted(
        stats.keys(),
        key=lambda x: (x[0], x[1], float(x[2]) if x[2] else -1)
    ):
        s = stats[(ds, model, thr)]
        n = s["es_total"]
        es_acc = s["es_ok"] / n if n else 0.0
        final_acc = s["final_ok"] / n if n else 0.0
        print(f"{ds:18s} | {model:28s} | thr={thr:6s} | es_acc={es_acc:.4f} | final_acc={final_acc:.4f} | n={n}")

    print("\n=== Overall by threshold ===")
    for thr in sorted(overall.keys(), key=lambda t: float(t) if t else -1):
        s = overall[thr]
        n = s["es_total"]
        es_acc = s["es_ok"] / n if n else 0.0
        final_acc = s["final_ok"] / n if n else 0.0
        print(f"thr={thr:6s} | es_acc={es_acc:.4f} | final_acc={final_acc:.4f} | n={n}")


if __name__ == "__main__":
    main()
