from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from itertools import repeat
from sympy import isprime
import math
import datasets
from utils.serve_vllm import chat_completion_request
import argparse
from pathlib import Path
import time
import json
from collections import defaultdict

# 统计四种情况 + 记录 Error
def caculate_dict(samples):
    conf = defaultdict(int)
    error_count = 0
    total_count = 0

    def to_bool(x):
        # 兼容 True/False、"True"/"False"、1/0 等
        if isinstance(x, bool):
            return x
        if isinstance(x, (int, float)):
            return bool(x)
        if isinstance(x, str):
            xs = x.strip().lower()
            if xs in {"true", "yes", "1"}:
                return True
            if xs in {"false", "no", "0"}:
                return False
        return None  # 无法解析

    for sample in samples:
        # sample 结构：(..., math_verify_is_equal, ..., llm_judge, yes_prob, no_prob)
        math_verify_is_equal = sample[4]                 # math_verify_is_equal
        pred = sample[6]               # llm_judge: "True"/"False"/"Error"
        math_verify_is_equal = to_bool(math_verify_is_equal)

        if pred == "Error":
            error_count += 1
            continue

        llm_judge = to_bool(pred)
        if math_verify_is_equal is None or llm_judge is None:
            # 解析异常就归为 error
            error_count += 1
            continue

        total_count += 1
        if math_verify_is_equal and llm_judge:
            conf["TP"] += 1  # 真实 True，判断 True
        elif (not math_verify_is_equal) and (not llm_judge):
            conf["TN"] += 1  # 真实 False，判断 False
        elif (not math_verify_is_equal) and llm_judge:
            conf["FP"] += 1  # 真实 False，判断 True
        elif math_verify_is_equal and (not llm_judge):
            conf["FN"] += 1  # 真实 True，判断 False

    # 打印结果
    TP, TN, FP, FN = conf["TP"], conf["TN"], conf["FP"], conf["FN"]
    print("---- Confusion Matrix (llm_judge vs. math_verify_is_equal) ----")
    print(f"TP (math_verify_is_equal=True,  llm_judge=True) : {TP}")
    print(f"TN (math_verify_is_equal=False, llm_judge=False): {TN}")
    print(f"FP (math_verify_is_equal=False, llm_judge=True) : {FP}")
    print(f"FN (math_verify_is_equal=True,  llm_judge=False): {FN}")
    print(f"Errors (pred=Error or parse fail): {error_count}")
    print(f"Evaluated (excluding errors): {total_count}")

REQUEST='''
You are given two answers: predict_ans and ground_truth.
Both are math expressions written in LaTeX or plain text.
Your task is to decide if they represent the same mathematical answer, even if their LaTeX formatting or symbols differ slightly.
Example input:
predict_ans = [\\frac{\sqrt{3}}{18},+\\infty)
ground_truth = [frac{sqrt{3}}{18}, +infty)
Example output:
Yes

Example input:
predict_ans = (\\frac{2}{3},1]
ground_truth = left(frac{2}{3}, 1right]
Example output:
Yes

Example input:
predict_ans = 2
ground_truth = 3,2
Example output:
No

'''
REQUEST_INPUT = "\nNow process the following new input:\npredict_ans: {predict_ans}\\ground_truth: {ground_truth}\n/no_think"


def _run_with_kwargs(kwargs):
    # 注意：必须是顶层可导入函数，若改用进程池要可 picklable
    return chat_completion_request(**kwargs)

if __name__ == "__main__":
    examples = datasets.load_dataset("json", data_files={"test": "/home/lijiakun25/math-inference/llm_output/olympiadbench_maths/Qwen3-8b/equal_judge.jsonl"})["test"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_of_models", type=int, default=1)
    parser.add_argument("--max_func_call", type=int, default=1)
    parser.add_argument("--debug", type=bool, default=False)
    parser.add_argument("--max_generate_workers", type=int, default=16)
    parser.add_argument("--data_name",default="olympiadbench_maths",type=str)
    parser.add_argument("--model_name_or_path",default="/home/lijiakun25/models/Qwen3-8b",type=str)
    args = parser.parse_args()

    model_name = args.model_name_or_path.strip("/").split("/")[-1]
    data_name = args.data_name

    output_path = Path("llm_output") / f"{data_name}/{model_name}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_file = output_path / "llm_judge.jsonl"


    samples = []
    
    for i,example in enumerate(tqdm(examples,total=len(examples),disable=False)):
        predict_ans = example["predict_ans"]
        ground_truth = example["ground_truth"]
        idx = example["idx"]
        is_equal = example["is_equal"]
        verify_text = REQUEST + REQUEST_INPUT.format(predict_ans=predict_ans,ground_truth=ground_truth)
        verify_prompt = [{"role": "user", "content": verify_text}]
        samples.append((idx,verify_prompt,predict_ans,ground_truth,is_equal))

    answers = []
    total = 0
    equal = 0
    run_time = time.strftime("%Y%m%d-%H%M%S", time.localtime())

    sample_td = tqdm(total=len(samples), desc='Example Generation')
    task_params = [
        dict(
            question=sample[1],
            args=args,
            tree_id=sample[0],
            n_sampling=1,
            timeout_sec=3600,
            need_get_next_token_prob=True,
            next_token=None,
            max_tokens=5,
            # 其余参数不写就走默认值；需要时在这里加
            # use_chat=False, stop_tokens=None, next_token=["Yes","No"], ...
        )
        for i, sample in enumerate(samples)
    ]
    
    outputs = []
    with ThreadPoolExecutor(max_workers=args.max_generate_workers * args.num_of_models) as executor:
        for res in executor.map(
            _run_with_kwargs,
            task_params #n_sampling 固定为 1
        ):
            outputs.append(res)
            sample_td.update(1)
    sample_td.close()

    assert len(samples) == len(outputs)

    samples = [samples[i] + (outputs[i],) for i in range(len(samples))]

    
    for i,sample in enumerate(samples):
        chat_resp = sample[5]
        yes_prob = 0
        no_prob = 0
        max_n = 0
        while(max_n < min(5,len(chat_resp["logits"][0])) and yes_prob + no_prob < 0.4):
            yn_output = chat_resp["logits"][0][max_n]
            prob_map = {tok: p for tok, p in yn_output.items()}
            yes_prob = prob_map.get("yes", 0.0) + prob_map.get("Yes", 0.0)
            no_prob  = prob_map.get("no", 0.0) + prob_map.get("No", 0.0)
            max_n += 1
        print(f"yes prob = {yes_prob},no_prob = {no_prob}")
        if yes_prob > no_prob and yes_prob + no_prob > 0.4:
            judge = "True"
        elif yes_prob < no_prob and yes_prob + no_prob > 0.4:
            judge = "False"
        else:
            judge = "Error"
        samples[i] = sample + (judge,yes_prob,no_prob)
        
    for i,sample in enumerate(samples):
        with open(output_file, "a", encoding="utf-8") as f:
            log_entry = {
                "idx": sample[0],
                "predict_ans": sample[2],
                "ground_truth": sample[3],
                "math_verify_is_equal": sample[4],
                "llm_judge": sample[6],                       # 我们根据 Yes/No 概率给出的判断
                "yes_prob": sample[7],
                "no_prob": sample[8],
                "prompt": sample[1],              # 记录完整 prompt，便于复现
            }
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    caculate_dict(samples)