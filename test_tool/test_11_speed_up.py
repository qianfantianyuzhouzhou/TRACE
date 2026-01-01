import os
import json
import re
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

# ================== CONFIG ==================
BASE_DIR = "/home/lijiakun25/math-inference/llm_output"
DATASET = "olympiadbench_maths_en"
MODEL_KEYWORD = "lama"     # 你可以改成具体模型名片段
MAX_EXAMPLES = 100
MIN_STEPS = 4              # step > 3
STOP_INDEX_IS_ONE_BASED = False

TOKENIZER_PATH = "/home/lijiakun25/models/Qwen3-8b"
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, use_fast=True)

PAT_OURS = re.compile(r"^ans_freq_conf_score_over_([0-9]*\.?[0-9]+)_k(\d+)_alpha([0-9]*\.?[0-9]+)$")

# ================== TOKEN CACHE ==================
_TOKEN_CACHE = {}

def token_len(text: str) -> int:
    if not text:
        return 0
    if text in _TOKEN_CACHE:
        return _TOKEN_CACHE[text]
    n = len(tokenizer.encode(text, add_special_tokens=False))
    _TOKEN_CACHE[text] = n
    return n

def get_step_text(entry):
    if not isinstance(entry, dict):
        return ""
    steps = entry.get("actions_from_root", [])
    if not steps:
        return ""
    last = steps[-1]
    return last if isinstance(last, str) else ""

def get_step_tokens(entry) -> int:
    return token_len(get_step_text(entry))

def prefix_tokens(group, stop_idx) -> int:
    return sum(get_step_tokens(group[i]) for i in range(stop_idx + 1))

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

def iter_target_files():
    ds_path = os.path.join(BASE_DIR, DATASET)
    for model_name in sorted(os.listdir(ds_path)):
        if "nothinking" in model_name:
            continue
        if MODEL_KEYWORD and MODEL_KEYWORD not in model_name:
            continue
        fpath = os.path.join(ds_path, model_name, "split_steps.jsonl")
        if os.path.isfile(fpath):
            yield model_name, fpath

# ================== Collect points ==================
def collect_points():
    xs_full = []
    ys_ratio = []
    used = 0

    for model_name, fpath in iter_target_files():
        print(f"[scan] {model_name}")

        with open(fpath, "r", encoding="utf-8") as f:
            for ln in f:
                if used >= MAX_EXAMPLES:
                    break
                ln = ln.strip()
                if not ln:
                    continue

                try:
                    obj = json.loads(ln)
                except Exception:
                    continue

                for group in normalize_to_groups(obj):
                    if used >= MAX_EXAMPLES:
                        break
                    if (not group) or (len(group) < MIN_STEPS):
                        continue

                    last = group[-1] if isinstance(group[-1], dict) else {}
                    es = last.get("early_stop_dict", {})
                    if not isinstance(es, dict) or not es:
                        continue

                    # all stop idx triggered by ours pattern
                    stop_candidates = []
                    for key, raw_idx in es.items():
                        if PAT_OURS.match(key):
                            idx = safe_stop_idx(raw_idx)
                            if idx is None or idx >= len(group):
                                continue
                            stop_candidates.append(idx)

                    if not stop_candidates:
                        continue

                    stop_idx = min(stop_candidates)  # earliest stop
                    full_tok = prefix_tokens(group, len(group) - 1)
                    stop_tok = prefix_tokens(group, stop_idx)

                    if full_tok <= 0 or stop_tok <= 0:
                        continue

                    ratio = stop_tok / full_tok  # <-- y axis
                    xs_full.append(full_tok)
                    ys_ratio.append(ratio)
                    used += 1

        if used >= MAX_EXAMPLES:
            break

    return np.array(xs_full), np.array(ys_ratio)

# ================== Plot ==================
def plot_scatter(xs, ys, out_png, out_pdf):
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })

    fig = plt.figure(figsize=(3.25, 2.2), dpi=300)

    # scatter
    plt.scatter(xs, ys, s=14, alpha=0.35)

    # baseline y=1
    plt.axhline(1.0, linestyle="--", linewidth=0.9, alpha=0.8, color="red", label="No speedup (y=1)")

    # helper lines (optional)
    plt.axhline(0.8, linestyle=":", linewidth=0.7, alpha=0.6)
    plt.axhline(0.6, linestyle=":", linewidth=0.7, alpha=0.6)

    plt.text(xs.min(), 0.8, "20% saving", fontsize=7, va="bottom")
    plt.text(xs.min(), 0.6, "40% saving", fontsize=7, va="bottom")

    plt.xlabel("Vanilla token cost (full_tok)")
    plt.ylabel("Normalized cost (stop_tok / full_tok)")
    plt.ylim(0, 1.05)

    plt.grid(True, linewidth=0.4, alpha=0.25)
    plt.tight_layout()

    plt.savefig(out_png, bbox_inches="tight", pad_inches=0.01)
    plt.savefig(out_pdf, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)

# ================== MAIN ==================
def main():
    xs, ys = collect_points()
    print(f"Collected {len(xs)} points.")

    if len(xs) == 0:
        print("No points found. Check MODEL_KEYWORD / dataset / pattern.")
        return

    print(f"Mean normalized cost: {ys.mean():.3f}")
    print(f"Median saving ratio: {(1 - np.median(ys))*100:.1f}%")

    plot_scatter(xs, ys,
                 out_png="speedup_scatter_cost_olympiadbench.png",
                 out_pdf="speedup_scatter_cost_olympiadbench.pdf")
    print("[Saved] speedup_scatter_cost_olympiadbench.png / .pdf")

if __name__ == "__main__":
    main()
