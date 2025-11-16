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
from utils.confidence_calculate import certainty_from_choice,calculate_confidence_metrics, cgrs_certrainty_score

file_lock = Lock()
def process_one_sample(i, n_of_sampling, sample, args, stop_seqs, data_name, output_file, error_file):
    """
    每个样本在自己的线程里处理，并在产生 row 时立即写入文件。
    这样同一题目的 step 写入顺序与生成顺序一致。
    """
    generate_step_list = []
    cnt = 0
    answer_list = []
    confidence_list = []
    gen_prompt = sample[1]

    step_rows = []
    
    early_stop = False
    early_stop_reason = ""
    need_search = False

    while True:
        cut_resp, stop_matches, batch_finish_reason = batched_stream_completion_cut_before_match(
            seqs=stop_seqs,
            args=args,
            prompt=gen_prompt,
            n=1,
            temperature=0.6,
            max_tokens=8192
        )
        if cut_resp == "context_overflow":
            with file_lock:
                with open(error_file, "a", encoding="utf-8") as f:
                    f.write(f"question: {i}, error type: {stop_matches}\n")
            with open(output_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                    "tree_id": i, "n_of_samplings": n_of_sampling,
                    "question": sample[0], "gt_ans": sample[2],
                    "model_id": args.model_name_or_path,
                    "status": "context_overflow", "detail": stop_matches
                }, ensure_ascii=False) + "\n")
            break
        if stop_matches and stop_matches[-1] == "</think>":
            cut_resp += stop_matches[-1]
        
        generate_step_list.append(cut_resp)
        generated_output = "".join(gen_step for gen_step in generate_step_list)
        gen_prompt = sample[1] + generated_output
        ans_resp_text, ans_resp_logits = get_answer_response(tree_id=i, generate_prompt=gen_prompt, sample=sample, args=args)



        my_confidence = certainty_from_choice(ans_resp_logits)
        cgrs_confidence = cgrs_certrainty_score(ans_resp_logits)
        baseline_confidence = calculate_confidence_metrics(ans_resp_logits, ans_resp_text)
        v = baseline_confidence.get("pred_conf_6", float("nan"))
        if not (isinstance(v, (int, float)) and np.isfinite(v)):
            baseline_confidence = "NAN ERROR"

        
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
            f"[Q{i} Solution{n_of_sampling} step{cnt}] confidence={my_confidence:.4f}, is_equal={is_equal}, llm_judge_equal={llm_judge_equal_print}, "
            f"new_ans={new_ans}, gt_ans={sample[2]}"
        )
        # print(top_probs)
        answer_list.append(new_ans)
        confidence_list.append(my_confidence)

                
        # 截断判断之第一步高置信度
        if not early_stop:
            if len(step_rows) == 1: # 第二步时判断第一步的confidence
                first_step = step_rows[0]
                strict_judge = math_equal(first_step.get("answer"),new_ans)
                if first_step.get("my_confidence") >= 0.85 and strict_judge:
                    early_stop = True
                    early_stop_reason = "step0_high_conf"
        
        # 截断判断之置信度jump
        if not early_stop:
            if len(step_rows) >= 2:
                pre_step = step_rows[-1]
                pre_2_step = step_rows[-2]
                if pre_step.get("my_confidence") - pre_2_step.get("my_confidence") >= 0.3 and pre_step.get("my_confidence") > 0.8:
                    if math_equal(pre_step.get("answer"), new_ans):
                        early_stop = True
                        early_stop_reason = f"conf_jump_at_{len(step_rows) - 1}"
        
        # 截断之单个step置信度极高
        if not early_stop:
            if len(step_rows) >= 1:
                pre_step = step_rows[-1]
                if pre_step.get("my_confidence") >= 0.9 and math_equal(pre_step.get("answer"),new_ans):
                    early_stop = True
                    early_stop_reason = f"conf_very_high_at_{len(step_rows)}"
        
        # print(f"[Q{i} Solution{n_of_sampling} step{cnt}] early stop {early_stop_reason}")

        # 探索条件
        best_child_list = None
        search_result_list = None
        if not early_stop:
            need_search = False
            if len(step_rows) >= 3:
                # need_search = True #TODO:调试
                pre_1_step = step_rows[-1]
                pre_2_step = step_rows[-2]
                pre_3_step = step_rows[-3]
                same_answer = (
                    math_equal(pre_1_step.get("answer"), pre_2_step.get("answer")) and
                    math_equal(pre_2_step.get("answer"), pre_3_step.get("answer"))
                )
                if same_answer:
                    confs = [
                        pre_1_step.get("my_confidence"),
                        pre_2_step.get("my_confidence"),
                        pre_3_step.get("my_confidence")
                    ]
                    # 确保都是有限数值（排除 None/NaN/inf）
                    valid = all(isinstance(c, (int, float)) and math.isfinite(c) for c in confs)
                    if valid and (max(confs) - min(confs) < 0.3):  # “低于” -> 使用 <
                        need_search = True
            # if need_search: #TODO:搜索的条件还需要进一步思考，在什么情况下需要进行搜索
                # have_searched = True
                # best_child_list = []
                # search_result_list = []

                # search_base_prompt = gen_prompt + "*** ...Wait, let me find another solution to verify."
                # for search_idx in range(args.search_depth):
                #     # print(f"[Q{i} Solution{n_of_sampling} step{cnt}] Search begin {search_idx} !")
                #     have_searched_text = ""
                #     for best_child in best_child_list:
                #         have_searched_text = have_searched_text + best_child[3]
                #     search_prompt = search_base_prompt + have_searched_text

                #     search_outputs = completion_request(question=search_prompt,args=args,tree_id=i,n_sampling=args.num_of_search_branch, temp=1.0, max_tokens=args.search_token_budget)
                #     search_outputs = search_outputs["texts"][0]

                #     search_result = []
                #     for search_output in search_outputs:
                #         search_get_ans_prompt = search_prompt + search_output
                #         search_response, search_probs = get_answer_response(tree_id=i,generate_prompt=search_get_ans_prompt,sample=sample,args=args)
                #         search_ans_extract_text = "*** We can get the question's Final Answer: \\boxed" + search_response
                #         search_ans = extract_answer(search_ans_extract_text, data_name=data_name)
                #         search_conf = certainty_from_choice(search_probs)
                #         search_math_equal = math_equal(search_ans, sample[2])
                #         search_llm_judge_equal = llm_judge_once(
                #             question=sample[0],
                #             ground_truth=sample[2],
                #             partial_response=search_ans_extract_text,
                #             args=args,
                #             tree_id=i
                #         )
                #         search_is_equal = (search_llm_judge_equal[0]).strip().lower() == "true" or search_math_equal
                #         search_result.append((search_ans,search_conf,search_is_equal,search_output))
                #     search_result_list.append(copy.deepcopy(search_result))

                #     best_child = None
                #     best_search_value = None
                #     for search_res in search_result:
                #         cur_search_value = 0
                #         search_ans,search_conf,_,_ = search_res
                #         if not math_equal(new_ans,search_ans):
                #             cur_search_value -= 1
                #         cur_search_value = cur_search_value + search_conf
                #         if best_child is None:
                #             best_child = copy.deepcopy(search_res)
                #             best_search_value = cur_search_value
                #         elif best_search_value > cur_search_value:
                #             best_child = copy.deepcopy(search_res)
                #             best_search_value = cur_search_value
                                        
# TODO:这个search是有问题的，在循环之后好像没有加到主内容中，可能是
        step_row = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "tree_id": i,
            "n_of_samplings":n_of_sampling,
            "question": sample[0],
            "gt_ans": sample[2],
            "stop_matches": stop_matches,
            "actions_from_root": copy.deepcopy(generate_step_list),
            "answer_extraction": llm_judge_partial_sol,
            "answer": new_ans,
            "my_confidence": my_confidence,
            "cgrs_confidence": cgrs_confidence,
            "baseline_confidence": baseline_confidence,
            "ans_probs": ans_resp_logits,
            "is_equal": is_equal,
            "llm_judge_equal": llm_judge_equal,
            "model_id": args.model_name_or_path,
            "pre_step_answer": copy.deepcopy(answer_list), 
            "pre_step_confidence": copy.deepcopy(confidence_list),
            "early_stop": early_stop,
            "early_stop_reason": early_stop_reason,
            "have_searched": need_search,
            "batch_finish_reason": batch_finish_reason,
        }
        step_rows.append(step_row)

        print(f"[Q{i} Solution{n_of_sampling} step{cnt}] len of stop is {len(stop_matches)}, batch_finish_reason is {batch_finish_reason}")
        cnt += 1
        if len(stop_matches) < args.match_limit and batch_finish_reason != "length":
            break
        
    with file_lock:
        with open(output_file, "a", encoding="utf-8") as f:
            for row in step_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[Q{i} Solution{n_of_sampling}] finished........................................................................")


def construct_prompt(question):
    request = (
        "<|im_start|>user\n{input}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
        "<|im_start|>assistant\n",
        "{output}",
        "\n\n",
    )
    prompt_temp = request
    input_template = prompt_temp[0]
    context = input_template.format(input=question)
    full_prompt = context + "<think>\n"
    return full_prompt.strip(" ")


def clear_files(data_name, model_name, args):
    output_path = Path("llm_output") / f"{data_name}/{model_name}"
    output_path.mkdir(parents=True, exist_ok=True)
    output_file = output_path / f"split_steps_{str(args.data_splition)}.jsonl"
    with open(output_file, "w", encoding="utf-8") as f:
        pass
    error_file = output_path / f"error_{str(args.data_splition)}.txt"
    with open(error_file, "w", encoding="utf-8") as f:
        pass
    return output_file, error_file

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_of_models", type=int, default=2)
    parser.add_argument("--max_func_call", type=int, default=1)
    parser.add_argument("--debug", type=bool, default=False)
    parser.add_argument("--max_generate_workers", type=int, default=16)
    parser.add_argument("--model_name_or_path", type=str, default="/home/lijiakun25/models/Qwen3-8b")
    parser.add_argument("--data_name",default="olympiadbench_maths_en",type=str)
    parser.add_argument("--data_splition",default=1,type=int)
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
        prompt = construct_prompt(question=question)
        samples.append((question,prompt,gt_ans,gt_cot, global_i))

    stop_seqs = ["Wait","But","Let me think","</think>"]
    output_file, error_file = clear_files(data_name=data_name, model_name=model_name, args=args)

    max_workers = max(1, int(args.max_generate_workers) * int(args.num_of_models))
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
