from openai import OpenAI
from typing import List, Dict, Any, Union,Optional
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from itertools import repeat
from sympy import isprime
from utils.serve_vllm import completion_request,chat_completion_request
from utils.parse import parse_ground_truth,parse_question
from utils.strip_string import extract_answer
from utils.grader import math_equal
from utils.data_loader import load_data
import argparse
import multiprocessing
from pathlib import Path
import math
import time
import json
from test_tool.test_extraction import data_processing
from threading import Lock
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import numpy as np

from test_10_tools import *

file_lock = Lock()

import random
from openai import OpenAI

def batched_completion_simple(
    args,
    prompt: str,
    **kwargs
):
    model = args.model_name_or_path
    num_of_models = args.num_of_models
    ports = [8000 + i for i in range(num_of_models)]
    urls = [f"http://127.0.0.1:{p}/v1" for p in ports]
    base_url = random.choice(urls)
    api_key = "EMPTY"

    # 判断是否是远程模型
    if "home" not in args.model_name_or_path:
        base_url = "https://api.chatanywhere.tech/v1"
        api_key = "sk-wQe1R9mTFuEFdlpHR6ijP1ISNSqbws6eQ35i7o1h1LVZyNmV"

    client = OpenAI(api_key=api_key, base_url=base_url)

    # ======== 核心：普通 Completion 非流式一次性输出 ========
    resp = client.completions.create(
        model=model,
        prompt=prompt,
        stream=False,   # 不流式
        **kwargs
    )

    # 取 text 内容
    return resp.choices[0].text

def process_one_sample(i, n_of_sampling, sample, args, stop_seqs, data_name, output_file, error_file):
    """
    每个样本在自己的线程里处理，并在产生 row 时立即写入文件。
    这样同一题目的 step 写入顺序与生成顺序一致。
    """

    gen_prompt = sample[1]

    step_rows = []

    output_text = batched_completion_simple(
        args=args,
        prompt=gen_prompt,
        n=1,
        temperature=0.6,
        max_tokens=16384
    )


    gen_prompt = sample[1] + output_text
    ans_resp_text, ans_resp_logits = get_answer_response(tree_id=i, generate_prompt=gen_prompt, sample=sample, args=args)
    
    llm_judge_partial_sol = "*** We can get the question's Final Answer: \\boxed" + ans_resp_text
    new_ans = extract_answer(llm_judge_partial_sol, data_name=data_name)

    is_equal = math_equal(new_ans, sample[2])
    llm_judge_equal = llm_judge_once(
        question=sample[0],
        ground_truth=sample[2],
        partial_response=llm_judge_partial_sol,
        args=args,
        tree_id=i
    )
    llm_judge_equal_print = llm_judge_equal[:3]
    print(
        f"[Q{i} Solution{n_of_sampling}] is_equal={is_equal}, llm_judge_equal={llm_judge_equal_print}, "
        f"new_ans={new_ans}, gt_ans={sample[2]}"
    )

    step_row = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "tree_id": i,
        "n_of_samplings":n_of_sampling,
        "question": sample[0],
        "gt_ans": sample[2],
        "answer_extraction": llm_judge_partial_sol,
        "answer": new_ans,
        "is_equal": is_equal,
        "llm_judge_equal": llm_judge_equal,
        "model_id": args.model_name_or_path,
        "model_output": [output_text],
    }
    step_rows.append(step_row)

        
    with file_lock:
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(step_rows, ensure_ascii=False) + "\n")
    print(f"[Q{i} Solution{n_of_sampling}] finished........................................................................")


def construct_nothink_prompt(question):
    if "Qwen" in model_name or "qwen" in model_name:
        request = (
            "<|im_start|>user\n{input}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
            "<|im_start|>assistant\n",
            "{output}",
            "\n\n",
        )
        prompt_temp = request
        input_template = prompt_temp[0]
        context = input_template.format(input=question)
        full_prompt = context + "<think>\n\n</think>\n\n"
    else: 
        request = (
            "<|im_start|>user\n{input}\nYou are an expert in this topic.Think about the problem internally.Then output A short explanation. and put your final answer within \\boxed{{}}.<|im_end|>\n"
            "<|im_start|>assistant\n",
            "{output}",
            "\n\n",
        )
        prompt_temp = request
        input_template = prompt_temp[0]
        context = input_template.format(input=question)
        full_prompt = context
    return full_prompt.strip(" ")


def clear_no_thinking_files(data_name, model_name, args):
    model_name = model_name + "nothinking"
    if args.data_splition > 0:
        output_path = Path("llm_output") / f"{data_name}/{model_name}"
        output_path.mkdir(parents=True, exist_ok=True)
        output_file = output_path / f"split_steps_{str(args.data_splition)}.jsonl"
        with open(output_file, "w", encoding="utf-8") as f:
            pass
        error_file = output_path / f"error_{str(args.data_splition)}.txt"
        with open(error_file, "w", encoding="utf-8") as f:
            pass
        return output_file, error_file
    else:
        output_path = Path("llm_output") / f"{data_name}/{model_name}"
        output_path.mkdir(parents=True, exist_ok=True)
        output_file = output_path / f"split_steps.jsonl"
        with open(output_file, "w", encoding="utf-8") as f:
            pass
        error_file = output_path / f"error.txt"
        with open(error_file, "w", encoding="utf-8") as f:
            pass
        return output_file, error_file

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_of_models", type=int, default=2)
    parser.add_argument("--max_func_call", type=int, default=1)
    parser.add_argument("--debug", type=bool, default=False)
    parser.add_argument("--max_generate_workers", type=int, default=16)
    parser.add_argument("--model_name_or_path", type=str, default="/home/lijiakun25/models/DeepSeek-R1-Distill-Llama-8b")
    parser.add_argument("--verify_model_name_or_path", type=str, default="/home/lijiakun25/models/DeepSeek-R1-Distill-Llama-8b")
    parser.add_argument("--data_name",default="olympiadbench_maths_en",type=str)
    parser.add_argument("--data_splition",default=0,type=int)
    parser.add_argument("--n_samplings",default=1,type=int)
    parser.add_argument("--dtype", default="float16", type=str)
    parser.add_argument("--match_limit", default=9, type=int)
    parser.add_argument("--search_depth", type=int, default=2)
    parser.add_argument("--num_of_search_branch", type=int, default=6)
    parser.add_argument("--search_token_budget", type=int, default=256)
    args = parser.parse_args()


    examples = load_data(data_name=args.data_name,data_path="")
    mid = len(examples) // 2
    dataset1 = examples.select(range(0, mid))
    dataset2 = examples.select(range(mid, len(examples)))
    start_index = None
    if args.data_splition == 1:
        examples = dataset1
        start_index = 0
    elif args.data_splition == 2:
        examples = dataset2
        start_index = mid
    elif args.data_splition == 0:
        start_index = 0
    else:
        raise KeyError

    # examples = examples.select(range(min(len(examples),30)))
    data_name = args.data_name
    model_name = args.model_name_or_path.strip("/").split("/")[-1]
  
    samples = []
    for local_i,example in enumerate(tqdm(examples,total=len(examples),disable=False)):
        global_i = start_index + local_i
        question = parse_question(example,data_name)
        gt_cot, gt_ans = parse_ground_truth(example, data_name)
        prompt = construct_nothink_prompt(question=question)
        samples.append((question,prompt,gt_ans,gt_cot, global_i))

    stop_seqs = ["Wait","But","Let me think","</think>"]
    output_file, error_file = clear_no_thinking_files(data_name=data_name, model_name=model_name, args=args)

    max_workers = max(1, int(args.max_generate_workers) * int(args.num_of_models))
    if "home" not in args.model_name_or_path:
        max_workers = args.max_generate_workers

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for i, sample in enumerate(samples):
            for j in range(args.n_samplings):
                fut = executor.submit(
                    process_one_sample,
                    sample[-1], j, sample, args, stop_seqs, data_name, output_file, error_file
                )
                futures.append(fut)

        for fut in tqdm(as_completed(futures), total=len(futures), desc="Processing", disable=False):
            fut.result()
