import json
from utils.strip_string import extract_answer
from utils.grader import math_equal
import argparse
from test_10_tools import *
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from tqdm import tqdm
import tiktoken

from transformers import AutoTokenizer

def truncate_to_max_tokens(text, tokenizer, max_tokens=32000):
    # 获取文本的 token 数量
    tokens = tokenizer.encode(text)
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens - 1000]  # 留一些空间避免超出限制
    return tokenizer.decode(tokens)

def judge_single(i, question, ground_truth, generated_output, tokenizer, args):
    """ 多线程执行的单个样本处理函数 """

    # 1) 提取最终答案
    new_ans = extract_answer(generated_output, data_name=args.data_name)

    # 2) 数值是否相同
    is_equal_math = math_equal(new_ans, ground_truth)

    # 3) 构造 llm_judge 输入
    gen_prompt = construct_get_answer_prompt(question) + generated_output

    truncated_gen_prompt = truncate_to_max_tokens(gen_prompt, tokenizer)

    ans_resp_text, ans_resp_logits = get_answer_response(tree_id=i, generate_prompt=truncated_gen_prompt, sample=[0,0,ground_truth], args=args)
    
    llm_judge_partial_sol = "*** We can get the question's Final Answer: \\boxed" + ans_resp_text

    llm_judge_equal = llm_judge_once(
        question=question,
        ground_truth=ground_truth,
        partial_response=llm_judge_partial_sol,
        args=args,
        tree_id=i
    )

    return {
        "index": i,
        "generated": copy.deepcopy([generated_output]),
        "question": question,
        "llm_judge_output": llm_judge_partial_sol,
        "predicted_answer": new_ans,
        "ground_truth": ground_truth,
        "is_equal": is_equal_math,
        "llm_judge_equal": llm_judge_equal,
    }


def process_deer_jsonl(path, args, max_workers=16):
    """ 多线程版本的 JSONL 处理 """
    samples = []

    # 读取所有 jsonl
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))

    results = []
    futures = []
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    # 创建线程池
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for i, sample in enumerate(samples):
            question = sample["question"]
            ground_truth = sample["gold_answer"]
            generated_output = sample["generated_responses"][0]
            futures.append(
                executor.submit(judge_single, i, question, ground_truth, generated_output, tokenizer, args)
            )

        # tqdm 显示进度
        for future in tqdm(as_completed(futures), total=len(futures), desc="LLM Judge"):
            if future.exception() is not None:
                # 终止其他任务
                executor.shutdown(cancel_futures=True)

                # 抛出异常，主线程立刻退出
                raise future.exception()

            results.append(future.result())

    # 按 index 排序（因为 as_completed 是乱序的）
    results.sort(key=lambda x: x["index"])

    return results

def process_tale_jsonl(path, args, max_workers=16):
    """ 处理TALE格式的JSONL文件 """
    samples = []

    # 读取TALE格式的jsonl
    total_token = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            total_token = total_token + int(data.get("token_cost"))
            # TALE格式通常包含：question, ground truth, budget_TALE, token_cost, prediction
            # 根据您的描述，调整字段映射
            sample = {
                "question": data.get("question", ""),
                "gold_answer": str(data.get("ground truth", "")),  # 转换为字符串
                "generated_responses": [data.get("prediction", "")]
            }
            samples.append(sample)
    
    avg_token = total_token / len(samples)
    print(f"avg_token: {avg_token}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)

    results = []
    futures = []

    # 创建线程池
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for i, sample in enumerate(samples):
            question = sample["question"]
            ground_truth = sample["gold_answer"]
            generated_output = sample["generated_responses"][0]
            futures.append(
                executor.submit(judge_single, i, question, ground_truth, generated_output, tokenizer, args)
            )

        # tqdm 显示进度
        for future in tqdm(as_completed(futures), total=len(futures), desc="LLM Judge TALE"):
            if future.exception() is not None:
                # 终止其他任务
                executor.shutdown(cancel_futures=True)

                # 抛出异常，主线程立刻退出
                raise future.exception()

            results.append(future.result())

    # 按 index 排序（因为 as_completed 是乱序的）
    results.sort(key=lambda x: x["index"])

    return results


import os

def parse_is_true(entry):
        """
        从 entry 中抽取布尔判定:
        - is_equal: bool
        - llm_judge_equal: list，取第一个元素，看是不是 "True"
        """
        if "is_equal" in entry and "llm_judge_equal" in entry:
            if entry.get("is_equal") is True:
                return True
            
            llm = entry.get("llm_judge_equal")
            if len(llm) > 0:
                return str(llm[0]).strip().lower() == "true"
            return False
        return False

def save_results_and_summary(results, args):
    """
    保存 details.jsonl 与 result.jsonl（正确率）
    """
    # --- 1. 输出目录 ---
    type_dir = os.path.join(args.output_path, args.type)
    os.makedirs(type_dir, exist_ok=True)

    details_path = os.path.join(type_dir, "details.jsonl")
    result_path = os.path.join(type_dir, "result.txt")

    # --- 2. 写 details.jsonl ---
    with open(details_path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # --- 3. 统计正确率 ---
    correct = sum(parse_is_true(r) for r in results)
    total = len(results)
    acc = correct / total if total else 0.0

    summary = {
        "total": total,
        "correct": correct,
        "accuracy": acc,
    }

    # --- 4. 写 result.jsonl ---
    with open(result_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False, indent=2))


    print(f"Accuracy = {acc:.4f} ({correct} {total})")

def construct_get_answer_prompt(question):
    request = (
        "<|im_start|>user\n{input}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
        "<|im_start|>assistant\n",
        "{output}",
        "\n\n",
    )
    input_template = request[0]
    context = input_template.format(input=question)
    full_prompt = context + "<think>\n"
    return full_prompt.strip(" ")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_of_models", type=int, default=1)
    parser.add_argument("--debug", type=bool, default=False)
    parser.add_argument("--type", type=str, default="DEER-DeepSeek-R1-Distill-Llama-8b") # DEER-DeepSeek-R1-Distill-Llama-8b
    parser.add_argument("--path", type=str, default="/home/lijiakun25/math-inference/llm_output/deer_outputs/DeepSeek-R1-Distill-Llama-8b/math500/greedy_p0.95_ratio0.8_len32000_temperature0.0_run_time1_no_thinking0_rep0_points1_policyavg2_1.jsonl")
    # /home/lijiakun25/math-inference/llm_output/deer_outputs/DeepSeek-R1-Distill-Llama-8b/olympiadbench/greedy_p0.95_ratio0.8_len32000_temperature0.0_run_time1_no_thinking0_rep0_points1_policyavg2_1.jsonl
    parser.add_argument("--model_name_or_path", type=str, default="/home/lijiakun25/models/Qwen3-8b")
    parser.add_argument("--verify_model_name_or_path", type=str, default="/home/lijiakun25/models/Qwen3-8b")
    parser.add_argument("--data_name",default="math",type=str)
    parser.add_argument("--data_splition",default=0,type=int)
    parser.add_argument("--n_samplings",default=1,type=int)
    parser.add_argument("--dtype", default="float16", type=str)
    parser.add_argument("--output_path", default="/home/lijiakun25/math-inference/llm_output/math_verify", type=str)
    args = parser.parse_args()

    max_workers= args.num_of_models * 16
    if "deer" in args.path:
        results = process_deer_jsonl(path=args.path, args=args)
    elif "tale" in args.path.lower():
        print(f"Processing TALE format: {args.path}")
        results = process_tale_jsonl(path=args.path, args=args, max_workers=max_workers)
    save_results_and_summary(results, args)
