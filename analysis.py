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
import multiprocessing
from pathlib import Path
import time
import json
import re
import Levenshtein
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

def deal_early_stop(log_entrys, early_stop_name_list, args, log_entrys_tokens):
    total_steps = 0
    total_token_count = 0
    early_stop_count = [0,0,0,0,0,0] # 第一个代表早停对，最终对，第二个代表早停错，最终对，第三个代表早停对，最终错，第四个代表早停错，最终错,第五个代表无早停，最终对，第六个代表无早停，最终错
    early_stop_idx_list = [[],[],[],[],[],[]]
    
    for group_idx, group in enumerate(log_entrys):
        llm_outputs_token_list = log_entrys_tokens[group_idx]
        early_stop_dict = group[-1].get("early_stop_dict")
        first_early_stop = -1
        
        for early_stop_name in early_stop_name_list:
            early_stop_step = early_stop_dict.get(early_stop_name, -1)
            if first_early_stop == -1:
                first_early_stop = early_stop_step
            elif first_early_stop > early_stop_step and early_stop_step >= 0:
                first_early_stop = early_stop_step
            
        
        if first_early_stop >= 0:
            cur_group_step = first_early_stop + 1
            total_steps += cur_group_step

            early_stop_is_true = parse_is_true(group[first_early_stop])
            last_is_true = parse_is_true(group[-1])
            a_index = 0 if last_is_true else 2
            b_index = 0 if early_stop_is_true else 1
            early_stop_count[a_index + b_index] = early_stop_count[a_index + b_index] + 1
            early_stop_idx_list[a_index + b_index].append(group_idx)
            
            token_count = sum(llm_outputs_token_list[:first_early_stop + 1])
        
        else:
            last_is_true = parse_is_true(group[-1])
            total_steps += len(group)
            if last_is_true:
                early_stop_count[-2] = early_stop_count[-2] + 1
                early_stop_idx_list[-2].append(group_idx)
            else:
                early_stop_count[-1] = early_stop_count[-1] + 1
                early_stop_idx_list[-1].append(group_idx)
            
            token_count = sum(llm_outputs_token_list)

        total_token_count += token_count
    
    avg_token_count = total_token_count / len(log_entrys)
    return early_stop_count, early_stop_idx_list, total_steps, avg_token_count

from utils.data_loader import load_data

if __name__ == "__main__":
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

    examples = load_data(data_name=args.data_name,data_path="")
    args = parser.parse_args()
    model_name = args.model_name_or_path.strip("/").split("/")[-1]

    train_dataset_path = f"llm_output/{args.data_name}/{model_name}/split_steps.jsonl"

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
            
    log_entrys_tokens = []
    for log_entry in tqdm(log_entrys, desc="Calculating tokens"):
        last_row = log_entry[-1]
        llm_outputs = last_row.get("actions_from_root")
        llm_outputs_tokens = []
        for llm_output in llm_outputs:
            token_count = len(
                tokenizer.encode(
                    llm_output,
                    add_special_tokens=False
                )
            )
            llm_outputs_tokens.append(token_count)
        assert len(llm_outputs_tokens) == len(llm_outputs)
        log_entrys_tokens.append(llm_outputs_tokens)
        

    early_stop_metrics = []

    all_acc_count, _ , all_steps, all_avg_token_count = deal_early_stop(log_entrys=log_entrys, early_stop_name_list=[], args=args, log_entrys_tokens=log_entrys_tokens)
    all_acc = all_acc_count[4] / (all_acc_count[5] + all_acc_count[4])

    for key in early_stop_key_list:

        early_stop_count, early_stop_idx_list, total_steps, avg_token_count = deal_early_stop(log_entrys=log_entrys, early_stop_name_list=[key], args=args, log_entrys_tokens=log_entrys_tokens)
        # 第一个代表早停对，最终对，第二个代表早停错，最终对，第三个代表早停对，最终错，第四个代表早停错，最终错,第五个代表无早停，最终对，第六个代表无早停，最终错
        correct_early_stops = early_stop_count[0] + early_stop_count[2]  # 正确的早停次数
        total_early_stops = sum(early_stop_count[:4])  # 只计算早停的总次数，忽略无早停的部分
        correct_drop_rate = correct_early_stops / total_early_stops if total_early_stops > 0 else 0

        total_correct = early_stop_count[0] + early_stop_count[2] + early_stop_count[4]
        total_count = sum(early_stop_count)
        total_acc = total_correct / total_count

        if early_stop_count[0] + early_stop_count[1] > 0:
            early_stop_recall = (early_stop_count[0] + early_stop_count[2]) / (early_stop_count[0] + early_stop_count[1])
        else:
            early_stop_recall = 0
        
        early_stop_metrics.append({
            'key': key,
            'total_early_stops': total_early_stops,
            'total_acc': total_acc,
            'correct_drop_rate': correct_drop_rate,
            'total_steps': total_steps,
            'avg_token_count': avg_token_count,
            'early_stop_recall': early_stop_recall,
            'early_stop_count': copy.deepcopy(early_stop_count),
            'all_acc': all_acc,
            'all_steps': all_steps,
            'all_avg_token_count': all_avg_token_count,
        })
    
    # 按照 total_early_stops, total_acc, correct_drop_rate, total_steps 进行排序
    sorted_metrics = sorted(early_stop_metrics, key=lambda x: (
        -x['total_acc'],  # 按早停的总次数升序排序
        -x['avg_token_count'],# 按正确下降率降序排序
        -x['early_stop_recall'],
        -x['total_early_stops'], # 按总体准确率降序排序
        x['total_steps']         # 按步数升序排序
    ))

    # 保存排序后的结果到文件
    with open(output_path / "early_stop_diff_strategy.txt", "w", encoding="utf-8") as f:
        for metric in sorted_metrics:
            line = f"Key: {metric['key']:<45} " \
                   f"Total Early Stops: {metric['total_early_stops']:>5} " \
                   f"Total Accuracy: {metric['total_acc']:>7.4f} " \
                   f"avg_token_count: {metric['avg_token_count']:>7.4f} " \
                   f"Early Stop Recall: {metric['early_stop_recall']:>7.4f} " \
                   f"Total Steps: {metric['total_steps']:>6}\n"
            f.write(line)
    
    jsonl_output_path = output_path / "early_stop_diff_strategy_detailed.jsonl"
    with open(jsonl_output_path, "w", encoding="utf-8") as f:
        for metric in sorted_metrics:
            # 将每个 metric 写入文件
            f.write(json.dumps(metric, ensure_ascii=False) + "\n")