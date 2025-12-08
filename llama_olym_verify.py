import json
from utils.strip_string import extract_answer
from utils.grader import math_equal
import argparse
from test_10_tools import *
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from tqdm import tqdm

def judge_single(i, j, entry, args):
    """ 多线程执行的单个样本处理函数 """

    llm_judge_equal = llm_judge_once(
        question=entry.get("question"),
        ground_truth=entry.get("gt_ans"),
        partial_response=entry.get("answer_extraction"),
        args=args,
        tree_id=i
    )

    entry["llm_judge_equal"] = llm_judge_equal
    


def process_deer_jsonl(path, args, max_workers=16):
    """ 多线程版本的 JSONL 处理 """
    samples = []

    # 读取所有 jsonl
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))

    results = []
    futures = []

    # 创建线程池
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for i, sample in enumerate(samples):
            for j,entry in  enumerate(sample):
                futures.append(
                    executor.submit(judge_single, i, j, entry, args)
                )

        # tqdm 显示进度
        for future in tqdm(as_completed(futures), total=len(futures), desc="LLM Judge"):
            if future.exception() is not None:
                # 终止其他任务
                executor.shutdown(cancel_futures=True)

                # 抛出异常，主线程立刻退出
                raise future.exception()

            future.result()


    return samples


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
    details_path = os.path.join(args.output_path, "split_steps_llm_judge.jsonl")
    os.makedirs(details_path, exist_ok=True)

    # --- 2. 写 details.jsonl ---
    with open(details_path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_of_models", type=int, default=1)
    parser.add_argument("--debug", type=bool, default=False)
    parser.add_argument("--path", type=str, default="/home/lijiakun25/deer/DEER/bashes/outputs/Qwen3-4b/olympiadbench/greedy_p0.95_ratio0.8_len32000_temperature0.0_run_time1_no_thinking0_rep0_points1_policyavg2.jsonl")
    parser.add_argument("--model_name_or_path", type=str, default="/home/lijiakun25/models/Qwen3-8b")
    parser.add_argument("--verify_model_name_or_path", type=str, default="/home/lijiakun25/models/Qwen3-8b")
    parser.add_argument("--data_name",default="olympiadbench_maths_en",type=str)
    parser.add_argument("--data_splition",default=0,type=int)
    parser.add_argument("--n_samplings",default=1,type=int)
    parser.add_argument("--dtype", default="float16", type=str)
    parser.add_argument("--output_path", default="/home/lijiakun25/math-inference/llm_output/olympiadbench_maths_en/DeepSeek-R1-Distill-Llama-8b/split_steps.jsonl", type=str)
    args = parser.parse_args()

    max_workers= args.num_of_models * 16
    results = process_deer_jsonl(path=args.path, args=args)
    save_results_and_summary(results, args)
