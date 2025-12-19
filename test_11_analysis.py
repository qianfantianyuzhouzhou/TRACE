from sympy import isprime
from transformers import AutoTokenizer
import math
import datasets
from utils.serve_vllm import completion_request,chat_completion_request
from tqdm import tqdm
from utils.parse import parse_ground_truth,parse_question
from utils.strip_string import extract_answer
from utils.grader import math_equal
import argparse
from pathlib import Path
import json
import os
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from statistics import mean
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from collections import defaultdict
import copy

def parse_is_true(entry):
        """
        从 entry 中抽取布尔判定:
        - is_equal: bool
        - llm_judge_equal: list[str]，取第一个元素，看是不是 "True"
        """
        if "is_equal" in entry and "llm_judge_equal" in entry:
            if entry.get("is_equal") is True:
                return True
            llm = entry.get("llm_judge_equal")
            if isinstance(llm, list) and len(llm) > 0:
                return str(llm[0]).strip().lower() == "true"
            return False
        return False

def collect_es1_wrong_es2_right_freq(
    log_entrys,
    early_stop_key_list,
    es1_substr="step_0_high_conf_over_",
    es2_substr="ans_freq_conf_score_over_",
):
    """
    返回：
      - sample_freq: dict[group_idx] = 该样本满足条件的次数
      - es1_list
      - es2_list
    """

    # 1. 找 name1 / name2 列表
    early_stop_name1_list = [
        k for k in early_stop_key_list if es1_substr in k
    ]
    early_stop_name2_list = [
        k for k in early_stop_key_list if es2_substr in k
    ]

    sample_freq = defaultdict(int)

    # 2. 穷举 (name1, name2)
    for es1_name in early_stop_name1_list:
        for es2_name in early_stop_name2_list:

            # 3. 遍历所有样本
            for group_idx, group in enumerate(log_entrys):
                if not group:
                    continue

                last_row = group[-1]
                early_stop_dict = last_row.get("early_stop_dict") or {}

                step1 = early_stop_dict.get(es1_name, -1)
                step2 = early_stop_dict.get(es2_name, -1)

                # 必须两个都触发
                if step1 < 0 or step2 < 0:
                    continue
                if step1 >= len(group) or step2 >= len(group):
                    continue

                es1_is_true = parse_is_true(group[step1])
                es2_is_true = parse_is_true(group[step2])

                # early_stop_name1 错 && early_stop_name2 对
                if (es1_is_true is False) and (es2_is_true is True):
                    sample_freq[group_idx] += 1

    return sample_freq, early_stop_name1_list, early_stop_name2_list

def collect_es1_wrong_es2_right_freq_with_pairs(
    log_entrys,
    early_stop_key_list,
    es1_substr="step_0_high_conf_over_",
    es2_substr="ans_freq_conf_score_over_",
):
    early_stop_name1_list = [k for k in early_stop_key_list if es1_substr in k]
    early_stop_name2_list = [k for k in early_stop_key_list if es2_substr in k]

    sample_freq = defaultdict(int)
    sample_pairs = defaultdict(list)  # group_idx -> [(es1_name, es2_name, step1, step2), ...]

    for es1_name in early_stop_name1_list:
        for es2_name in early_stop_name2_list:
            for group_idx, group in enumerate(log_entrys):
                if not group:
                    continue
                early_stop_dict = (group[-1].get("early_stop_dict") or {})

                step1 = early_stop_dict.get(es1_name, -1)
                step2 = early_stop_dict.get(es2_name, -1)

                if step1 < 0 or step2 < 0:
                    continue
                if step1 >= len(group) or step2 >= len(group):
                    continue

                es1_is_true = parse_is_true(group[step1])
                es2_is_true = parse_is_true(group[step2])

                if (es1_is_true is False) and (es2_is_true is True):
                    sample_freq[group_idx] += 1
                    sample_pairs[group_idx].append((es1_name, es2_name, step1, step2))

    return sample_freq, sample_pairs, early_stop_name1_list, early_stop_name2_list


def find_case_es1_wrong_es2_right(
    log_entrys,
    early_stop_name1,
    early_stop_name2,
    return_entries=True,
):
    """
    找出：early_stop_name1 早停错误 && early_stop_name2 早停正确 的样本

    返回：
      - ids: 满足条件的 group_idx 列表
      - examples: (可选) 每个样本的关键信息，便于排查
    """
    ids = []
    examples = []

    for group_idx, group in enumerate(log_entrys):
        if not group:
            continue

        early_stop_dict = (group[-1].get("early_stop_dict") or {})
        step1 = early_stop_dict.get(early_stop_name1, -1)
        step2 = early_stop_dict.get(early_stop_name2, -1)

        # 两个都必须触发
        if step1 is None: step1 = -1
        if step2 is None: step2 = -1
        if step1 < 0 or step2 < 0:
            continue

        # 防御：step 越界就跳过
        if step1 >= len(group) or step2 >= len(group):
            continue

        es1_is_true = parse_is_true(group[step1])
        es2_is_true = parse_is_true(group[step2])

        # early_stop_name1 错 && early_stop_name2 对
        if (es1_is_true is False) and (es2_is_true is True):
            ids.append(group_idx)

            if return_entries:
                examples.append({
                    "id": group_idx,
                    "es1_name": early_stop_name1,
                    "es1_step": step1,
                    "es1_is_true": es1_is_true,
                    "es1_entry": group[step1],
                    "es2_name": early_stop_name2,
                    "es2_step": step2,
                    "es2_is_true": es2_is_true,
                    "es2_entry": group[step2],
                    "final_is_true": parse_is_true(group[-1]),
                    "final_entry": group[-1],
                })

    return (ids, examples) if return_entries else ids
from utils.data_loader import load_data

if __name__ == "__main__":
    
    model_name = "/home/lijiakun25/models/Qwen3-8b"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    vocab_size = tokenizer.vocab_size
    print(f"Vocab size of the tokenizer: {vocab_size}")
    stop_tokens = ["\n\n"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--num_of_models", type=int, default=1)
    parser.add_argument("--max_func_call", type=int, default=1)
    parser.add_argument("--debug", type=bool, default=False)
    parser.add_argument("--max_generate_workers", type=int, default=16)
    parser.add_argument("--model_name_or_path", type=str, default="gemini-2.5-flash-nothinking")
    parser.add_argument("--verify_model_name_or_path", type=str, default="/home/lijiakun25/models/Qwen3-8b")
    parser.add_argument("--data_name",default="math",type=str)
    args = parser.parse_args()

    tokenizer_model_id = args.model_name_or_path
    if"home" not in args.model_name_or_path:
        tokenizer_model_id = args.verify_model_name_or_path

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_model_id,
        trust_remote_code=True,  # Qwen 系列一般要这个
    )

    path1 = '/home/lijiakun25/math-inference/llm_output/olympiadbench_maths_en/Qwen3-8b/split_steps_1.jsonl'
    path2 = '/home/lijiakun25/math-inference/llm_output/olympiadbench_maths_en/Qwen3-8b/split_steps_2.jsonl'
    output_path = '/home/lijiakun25/math-inference/llm_output/olympiadbench_maths_en/Qwen3-8b/split_steps.jsonl'
    # merge_inputs(path1, path2, output_path)

    examples = load_data(data_name=args.data_name,data_path="")
    examples = examples.select(range(min(len(examples),200)))
    args = parser.parse_args()
    model_name = args.model_name_or_path.strip("/").split("/")[-1]

    train_dataset_path = f"/home/lijiakun25/math-inference/llm_output/{args.data_name}/{model_name}/split_steps.jsonl"

    log_entrys = []
    with open(train_dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                log_entry = json.loads(line)
                log_entrys.append(log_entry)
            except json.JSONDecodeError as e:
                print(f"读取错误：{e}")

    sorted_log_entrys = sorted(log_entrys, key=lambda x: x[0]['tree_id'])
    log_entrys = sorted_log_entrys
    
    data_name = args.data_name

    output_path = Path("llm_output")/f"{data_name}/{model_name}/conf_analysis/"



    output_path.mkdir(parents=True, exist_ok=True)

    early_stop_key_list = []
    for log_entry in log_entrys:
        last_row = log_entry[-1]
        early_stop_dict = last_row.get("early_stop_dict")
        for key in early_stop_dict.keys():
            if key not in early_stop_key_list:
                early_stop_key_list.append(key)

    sample_freq, es1_list, es2_list = collect_es1_wrong_es2_right_freq(
        log_entrys=log_entrys,
        early_stop_key_list=early_stop_key_list,
        es1_substr="step_0_high_conf_over_",
        es2_substr="ans_freq_conf_score_over_",
    )

    print(f"Found es1 keys: {len(es1_list)}")
    print(f"Found es2 keys: {len(es2_list)}")
    print(f"Matched samples: {len(sample_freq)}")

    sample_freq, sample_pairs, es1_list, es2_list = collect_es1_wrong_es2_right_freq_with_pairs(
        log_entrys=log_entrys,
        early_stop_key_list=early_stop_key_list,
    )

    top_items = sorted(sample_freq.items(), key=lambda x: x[1], reverse=True)
    top_k = 20

    for group_idx, freq in top_items[:top_k]:
        print("="*80)
        print(f"[ID={group_idx}] freq={freq} tree_id={log_entrys[group_idx][0].get('tree_id')}")
        # 打印前10个命中组合
        for (es1_name, es2_name, step1, step2) in sample_pairs[group_idx][:10]:
            print(f"  es1={es1_name} step1={step1} es1_true={parse_is_true(log_entrys[group_idx][step1])} | "
                f"es2={es2_name} step2={step2} es2_true={parse_is_true(log_entrys[group_idx][step2])}")
    
    # output_path 是你已经 mkdir 的 Path
    freq_out = output_path / "es1_wrong_es2_right_sample_freq.json"
    pairs_out = output_path / "es1_wrong_es2_right_sample_pairs.json"

    with open(freq_out, "w", encoding="utf-8") as f:
        json.dump(sample_freq, f, ensure_ascii=False, indent=2)

    # sample_pairs 里是 tuple，json 里需要 list
    sample_pairs_json = {str(k): [list(x) for x in v] for k, v in sample_pairs.items()}
    with open(pairs_out, "w", encoding="utf-8") as f:
        json.dump(sample_pairs_json, f, ensure_ascii=False, indent=2)

    print("Saved:", str(freq_out))
    print("Saved:", str(pairs_out))

