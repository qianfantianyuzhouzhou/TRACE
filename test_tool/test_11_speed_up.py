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
MAX_EXAMPLES = 200
MIN_STEPS = 4              # step > 3
STOP_INDEX_IS_ONE_BASED = False
MAX_FULLTOK = 20000      # 扔掉 full_tok > 20000
SCALE = 1000.0           # 坐标按 1k tokens 缩放，tick 显示 10, 20...

TOKENIZER_PATH = "/home/lijiakun25/models/DeepSeek-R1-Distill-Llama-8b"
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
    ys_stop = []
    used = 0

    for model_name, fpath in iter_target_files():
        print(f"[scan] model={model_name}")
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

                    # vanilla cost
                    full_tok = prefix_tokens(group, len(group) - 1)
                    if full_tok <= 0:
                        continue
                    if full_tok > MAX_FULLTOK:
                        continue

                    # default: no early stop
                    stop_tok = full_tok

                    # check early_stop_dict for ours triggers
                    last = group[-1] if isinstance(group[-1], dict) else {}
                    es = last.get("early_stop_dict", {})
                    if isinstance(es, dict) and es:
                        stop_candidates = []
                        for key, raw_idx in es.items():
                            if PAT_OURS.match(key):
                                idx = safe_stop_idx(raw_idx)
                                if idx is None or idx >= len(group):
                                    continue
                                stop_candidates.append(idx)

                        # if triggered, use earliest stop
                        if stop_candidates:
                            stop_idx = min(stop_candidates)
                            stop_tok = prefix_tokens(group, stop_idx)
                            if stop_tok <= 0:
                                stop_tok = full_tok   # fallback safety

                    xs_full.append(full_tok)
                    ys_stop.append(stop_tok)
                    used += 1

        if used >= MAX_EXAMPLES:
            break

    return np.array(xs_full), np.array(ys_stop)


def plot_scatter(xs, ys, out_png, out_pdf):

    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })

    SCALE = 1000.0  # k tokens display
    xs_k = xs / SCALE
    ys_k = ys / SCALE

    # ✅ average ratio in original scale (same as in scaled)
    ratios = ys / xs
    r_avg = float(np.mean(ratios))

    fig = plt.figure(figsize=(3.2, 2.3), dpi=300)

    # scatter
    plt.scatter(xs_k, ys_k, s=14, alpha=0.30)

    ax = plt.gca()
    ax.tick_params(axis="x", pad=1)
    ax.tick_params(axis="y", pad=1)

    lo = min(xs_k.min(), ys_k.min())
    hi = max(xs_k.max(), ys_k.max())

    # ✅ vanilla baseline y=x
    plt.plot([lo, hi], [lo, hi],
             linestyle="--", linewidth=1.0, color="red",
             label="Vanilla (y=x)")


    plt.xlabel("Token Budget (×1k)", labelpad=1)
    plt.ylabel("Generation Time", labelpad=1)
    plt.xlim(lo, hi)
    plt.ylim(lo, hi)

    plt.grid(True, linewidth=0.4, alpha=0.22)
    plt.legend(frameon=False, loc="upper left", handlelength=1.6)
    plt.tight_layout()

    plt.savefig(out_png, bbox_inches="tight", pad_inches=0.01)
    plt.savefig(out_pdf, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)

    print(f"[Info] Avg(method/vanilla) = {r_avg:.4f}")
# ================== MAIN ==================
def main():
    xs, ys = collect_points()
    print(f"Collected {len(xs)} points.")
    if len(xs) == 0:
        print("No points found. Check dataset/model filter or early_stop_dict pattern.")
        return

    # summary speedup
    speedup = xs / ys
    print(f"P50 speedup: {np.percentile(speedup, 50):.2f}×")
    print(f"P90 speedup: {np.percentile(speedup, 90):.2f}×")
    print(f"Mean speedup:{np.mean(speedup):.2f}×")

    plot_scatter(xs, ys,
                 out_png="cost_scatter_olympiadbench.png",
                 out_pdf="cost_scatter_olympiadbench.pdf")
    print("[Saved] cost_scatter_olympiadbench.png / .pdf")

if __name__ == "__main__":
    main()