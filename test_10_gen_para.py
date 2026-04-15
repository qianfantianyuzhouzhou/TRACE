from tqdm import tqdm
from utils.parse import parse_ground_truth,parse_question
from utils.strip_string import extract_answer
from utils.grader import math_equal
from utils.data_loader import load_data
import argparse
from pathlib import Path
import time
import json
from threading import Lock
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from test_10_tools import (
    batched_stream_completion_cut_before_match,
    get_answer_response,
    llm_judge_once,
)
from utils.confidence_calculate import certainty_from_choice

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
    
    early_stop_reason = ""
    early_stop_dict = {}

    while True:
        cut_resp, stop_matches, batch_finish_reason = batched_stream_completion_cut_before_match(
            stop_tokens=stop_seqs,
            args=args,
            prompt=gen_prompt,
            n=1,
            temperature=0.6,
            max_tokens=8192
        )
        if cut_resp == "context_overflow" or cut_resp == "unknown_error":
            with file_lock:
                with open(error_file, "a", encoding="utf-8") as f:
                    f.write(f"question: {i}, error type: {stop_matches}\n")

            with open(error_file, "a", encoding="utf-8") as f:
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

        # print(f"[Q{i} Solution{n_of_sampling} step{cnt}] early stop {early_stop_reason}")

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
            "ans_probs": ans_resp_logits,
            "is_equal": is_equal,
            "llm_judge_equal": llm_judge_equal,
            "model_id": args.model_name_or_path,
            "pre_step_answer": copy.deepcopy(answer_list), 
            "pre_step_confidence": copy.deepcopy(confidence_list),
            "batch_finish_reason": batch_finish_reason,
        }
        step_rows.append(step_row)

        # 答案频率 + confidence 动态
        # 停止条件：
        # score(a) = α * freq(a) + (1 - α) * avgConf(a)
        # 若存在答案 a 满足 score(a) > threshold 则 early stop

        if len(step_rows) >= 2:
            k_list = [4, 5, 6, 7, 8]  # 窗口大小
            alpha_list = [0.3, 0.5, 0.7]  # 频率的权重
            threshold_list = [0.7, 0.8, 0.9]  # 分数阈值

            for k in k_list:
                if len(step_rows) >= k:
                    recent_rows = step_rows[-k:]
                    answers = [row.get("answer") for row in recent_rows]
                    confs = [row.get("my_confidence", 0) for row in recent_rows]

                    # 统计：答案 -> (频率, 平均confidence)
                    stats = {}  # { ans : {"freq": x, "conf_sum": y} }

                    for ans, conf in zip(answers, confs):
                        if ans not in stats:
                            stats[ans] = {"freq": 0, "conf_sum": 0.0}
                        stats[ans]["freq"] += 1
                        stats[ans]["conf_sum"] += conf

                    # 遍历每个出现过的答案，计算 score
                    for ans, st in stats.items():
                        freq = st["freq"] / k
                        avg_conf = st["conf_sum"] / st["freq"]

                        for alpha in alpha_list:
                            score = alpha * freq + (1 - alpha) * avg_conf

                            for threshold in threshold_list:
                                if score >= threshold:
                                    early_stop_step = len(step_rows) - 1
                                    early_stop_reason = (
                                        f"ans_freq_conf_score_over_{threshold}"
                                        f"_k{k}_alpha{alpha}"
                                    )
                                    if early_stop_reason not in early_stop_dict:
                                        early_stop_dict[early_stop_reason] = early_stop_step
        
        step_row["early_stop_dict"] = copy.deepcopy(early_stop_dict)

        print(f"[Q{i} Solution{n_of_sampling} step{cnt}] len of stop is {len(stop_matches)}, batch_finish_reason is {batch_finish_reason}")
        cnt += 1
        if len(stop_matches) < args.match_limit and batch_finish_reason != "length":
            break
        
    with file_lock:
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(step_rows, ensure_ascii=False) + "\n")
    print(f"[Q{i} Solution{n_of_sampling}] finished........................................................................")


def construct_prompt(question, model_name):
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
        full_prompt = context + "<think>\n"
    elif "Llama" in model_name or "llama" in model_name:
        request = "<|im_start|>user\n{input}\nYou are an expert in this topic.Think about the problem internally.Then output A short explanation. and put your final answer within \\boxed{{}}.<|im_end|>\n<|im_start|>assistant\n"
        full_prompt = request.format(input=question)
        input_template = request
        full_prompt = input_template.format(input=question)
    else:
        request = (
            "You are a careful and logical assistant.\n"
            "Please reason step by step, and put your final answer within \\boxed{{}}.\n\n"
            "Question: {input}\n\n"
            "Solution:"
        )
        full_prompt = request.format(input=question)
        input_template = request
        full_prompt = input_template.format(input=question)
    return full_prompt.strip(" ")


def clear_files(data_name, model_name, args):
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
    parser.add_argument("--num_of_models", type=int, default=1)
    parser.add_argument("--max_func_call", type=int, default=1)
    parser.add_argument("--max_generate_workers", type=int, default=16)
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--verify_model_name_or_path", type=str, required=True)
    parser.add_argument("--data_name",default="aime25",type=str)
    parser.add_argument("--n_samplings",default=1,type=int)
    parser.add_argument("--match_limit", default=7, type=int)
    args = parser.parse_args()

    examples = load_data(data_name=args.data_name,data_path="")
    # examples = examples.select(range(min(len(examples),30)))
    data_name = args.data_name
    model_name = args.model_name_or_path.strip("/").split("/")[-1]

    samples = []
    for local_i,example in enumerate(tqdm(examples,total=len(examples),disable=False)):
        question = parse_question(example, data_name)
        gt_cot, gt_ans = parse_ground_truth(example, data_name)
        prompt = construct_prompt(question=question,model_name=model_name)
        samples.append((question, prompt, gt_ans, gt_cot, local_i))

    stop_seqs = ["Wait","But","Let me think","</think>", "Alternatively"]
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
