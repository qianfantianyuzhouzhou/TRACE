import os
import json
import re
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

# ================== CONFIG ==================
BASE_DIR = "/home/lijiakun25/math-inference/llm_output"

DATASET = "olympiadbench_maths_en"          # 指定数据集
MODEL_KEYWORD = "lama"             # 先用关键词过滤模型，你可以改成具体模型名
MAX_EXAMPLES = 100                 # 只取前100个满足条件的例子
MIN_STEPS = 4                      # step > 3  => 至少4步

STOP_INDEX_IS_ONE_BASED = False

TOKENIZER_PATH = "/home/lijiakun25/models/DeepSeek-R1-Distill-Llama-8b"
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, use_fast=True)

# ours trigger pattern
PAT_OURS = re.compile(
    r"^ans_freq_conf_score_over_([0-9]*\.?[0-9]+)_k(\d+)_alpha([0-9]*\.?[0-9]+)$"
)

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
    s = 0
    for i in range(stop_idx + 1):
        s += get_step_tokens(group[i])
    return s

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

# ================== locate file ==================
def iter_target_files():
    """
    Iterate BASE_DIR/<dataset>/<model>/split_steps.jsonl
    with dataset fixed and model filtered by MODEL_KEYWORD
    """
    ds_path = os.path.join(BASE_DIR, DATASET)
    if not os.path.isdir(ds_path):
        raise FileNotFoundError(f"Dataset path not found: {ds_path}")

    for model_name in sorted(os.listdir(ds_path)):
        if "nothinking" in model_name:
            continue
        if MODEL_KEYWORD and (MODEL_KEYWORD not in model_name):
            continue
        model_path = os.path.join(ds_path, model_name)
        fpath = os.path.join(model_path, "split_steps.jsonl")
        if os.path.isfile(fpath):
            yield model_name, fpath

# ================== core: collect speedups ==================
def collect_speedups():
    speedups = []
    used = 0

    for model_name, fpath in iter_target_files():
        print(f"[scan] model={model_name} file={fpath}")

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

                    # find ALL triggers that match ours pattern (any k/alpha/thr)
                    stop_candidates = []
                    for key, raw_idx in es.items():
                        if PAT_OURS.match(key):
                            idx = safe_stop_idx(raw_idx)
                            if idx is None:
                                continue
                            if idx >= len(group):
                                continue
                            stop_candidates.append(idx)

                    if not stop_candidates:
                        continue

                    # choose earliest stop among any ours triggers
                    stop_idx = min(stop_candidates)

                    full_tok = prefix_tokens(group, len(group) - 1)
                    stop_tok = prefix_tokens(group, stop_idx)

                    if stop_tok <= 0:
                        continue

                    speedup = full_tok / stop_tok
                    speedups.append(speedup)
                    used += 1

        if used >= MAX_EXAMPLES:
            break

    return speedups

# ================== plotting ==================
def plot_cdf(speedups, out_png, out_pdf):
    x = np.sort(np.array(speedups))
    y = np.arange(1, len(x) + 1) / len(x)

    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "lines.linewidth": 1.2,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })

    fig = plt.figure(figsize=(3.25, 2.1), dpi=300)
    plt.plot(x, y, marker=None)

    # annotate median & p90
    med = np.percentile(x, 50)
    p90 = np.percentile(x, 90)
    plt.axvline(med, linestyle="--", linewidth=0.8, alpha=0.7)
    plt.axvline(p90, linestyle="--", linewidth=0.8, alpha=0.7)

    plt.text(med, 0.05, f"P50={med:.2f}×", rotation=90, va="bottom", ha="right", fontsize=7)
    plt.text(p90, 0.05, f"P90={p90:.2f}×", rotation=90, va="bottom", ha="right", fontsize=7)

    plt.xlabel("Token Speedup  (Vanilla tokens / Early-stop tokens)")
    plt.ylabel("Fraction of examples")
    plt.ylim(0, 1.0)
    plt.xlim(max(1.0, x.min()*0.98), x.max()*1.02)

    plt.grid(True, linewidth=0.4, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight", pad_inches=0.01)
    plt.savefig(out_pdf, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)

def plot_hist(speedups, out_png, out_pdf):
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

    fig = plt.figure(figsize=(3.25, 2.1), dpi=300)
    plt.hist(speedups, bins=20)
    plt.xlabel("Token Speedup  (Vanilla / Early-stop)")
    plt.ylabel("# Examples")
    plt.grid(True, linewidth=0.4, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight", pad_inches=0.01)
    plt.savefig(out_pdf, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)

# ================== MAIN ==================
def main():
    speedups = collect_speedups()
    print(f"\nCollected {len(speedups)} examples.")

    if not speedups:
        print("No examples found. Check dataset/model filter or early_stop_dict keys.")
        return

    print(f"P50 speedup = {np.percentile(speedups, 50):.3f}×")
    print(f"P90 speedup = {np.percentile(speedups, 90):.3f}×")
    print(f"Mean speedup= {np.mean(speedups):.3f}×")

    # save plots
    plot_cdf(speedups,
             out_png="speedup_cdf_olympiadbench.png",
             out_pdf="speedup_cdf_olympiadbench.pdf")
    plot_hist(speedups,
              out_png="speedup_hist_olympiadbench.png",
              out_pdf="speedup_hist_olympiadbench.pdf")

    print("[Saved] speedup_cdf_olympiadbench.png / .pdf")
    print("[Saved] speedup_hist_olympiadbench.png / .pdf")

if __name__ == "__main__":
    main()
