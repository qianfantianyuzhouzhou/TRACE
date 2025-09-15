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
from test_tool.olympiad_judge import AutoScoringJudge

from collections import defaultdict

def caculate_dict(samples):
    """
    统计：
      1) llm_judge 相对 math_verify_is_equal 的四格 + 预测 True/False 数量
      2) auto_judge_result 相对 math_verify_is_equal 的四格 + 预测 True/False 数量
    说明：
      - 仅当参考值(ref=math_verify_is_equal)与预测值能解析为布尔时计入四格；
      - 解析失败或预测为 "Error" 等情况记为 跳过/错误，不计入四格与 True/False 总数。
    """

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
            if xs in {"error", "nan", "none", ""}:
                return None
        return None  # 无法解析

    def extract_pred(val):
        """
        从 llm_judge/auto_judge_result 中抽取布尔预测：
          - 支持字符串/布尔/数值
          - 若是字典，优先读取 is_equal/equal/result/pred/prediction
        """
        if isinstance(val, dict):
            for key in ("is_equal", "equal", "result", "pred", "prediction"):
                if key in val:
                    val = val[key]
                    break
        return to_bool(val)

    # 四格计数器（各方法各一套）
    cells_llm = defaultdict(int)   # 键：'ref=True & pred=True' 等
    cells_auto = defaultdict(int)

    # 预测为 True/False 的数量
    totals_llm = {"True": 0, "False": 0}
    totals_auto = {"True": 0, "False": 0}

    # 跳过/错误计数
    err_llm = 0
    err_auto = 0

    for sample in samples:
        # 保护：索引长度不足时跳过
        if len(sample) < 10:
            continue

        ref = to_bool(sample[4])                         # math_verify_is_equal
        llm = extract_pred(sample[6] if len(sample) > 6 else None)    # llm_judge
        auto = extract_pred(sample[9] if len(sample) > 9 else None)   # auto_judge_result

        # 参考值无法解析，则这条样本对两侧都无法计入四格
        if ref is None:
            continue

        # 统计 LLM
        if llm is None:
            err_llm += 1
        else:
            if llm:
                totals_llm["True"] += 1
            else:
                totals_llm["False"] += 1

            if ref and llm:
                cells_llm["ref=True & pred=True"] += 1
            elif ref and not llm:
                cells_llm["ref=True & pred=False"] += 1
            elif (not ref) and llm:
                cells_llm["ref=False & pred=True"] += 1
            else:
                cells_llm["ref=False & pred=False"] += 1

        # 统计 Auto
        if auto is None:
            err_auto += 1
        else:
            if auto:
                totals_auto["True"] += 1
            else:
                totals_auto["False"] += 1

            if ref and auto:
                cells_auto["ref=True & pred=True"] += 1
            elif ref and not auto:
                cells_auto["ref=True & pred=False"] += 1
            elif (not ref) and auto:
                cells_auto["ref=False & pred=True"] += 1
            else:
                cells_auto["ref=False & pred=False"] += 1

    def print_four(title, cells, totals, errors):
        print(f"---- {title} ----")
        print(f"ref=True  & pred=True : {cells['ref=True & pred=True']}")
        print(f"ref=True  & pred=False: {cells['ref=True & pred=False']}")
        print(f"ref=False & pred=True : {cells['ref=False & pred=True']}")
        print(f"ref=False & pred=False: {cells['ref=False & pred=False']}")
        print(f"pred=True  数量: {totals['True']}")
        print(f"pred=False 数量: {totals['False']}")
        print(f"跳过/错误(不计入四格): {errors}")
        print()

    print_four("LLM 判定 vs. math_verify_is_equal", cells_llm, totals_llm, err_llm)
    print_four("Auto 判定 vs. math_verify_is_equal", cells_auto, totals_auto, err_auto)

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
            max_tokens=10,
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
        while(max_n < min(10,len(chat_resp["logits"][0])) and yes_prob + no_prob < 0.3):
            yn_output = chat_resp["logits"][0][max_n]
            prob_map = {tok: p for tok, p in yn_output.items()}
            yes_prob = prob_map.get("yes", 0.0) + prob_map.get("Yes", 0.0)
            no_prob  = prob_map.get("no", 0.0) + prob_map.get("No", 0.0)
            max_n += 1
        print(f"yes prob = {yes_prob},no_prob = {no_prob}")
        if yes_prob > no_prob and yes_prob + no_prob > 0.3:
            judge = "True"
        elif yes_prob < no_prob and yes_prob + no_prob > 0.3:
            judge = "False"
        else:
            judge = "Error"
        
        pred = 1e-5
        autoscoringjudge = AutoScoringJudge()
        auto_judge_result = autoscoringjudge.judge(expression1=sample[2],expression2=sample[3],precision=pred)
        samples[i] = sample + (judge,yes_prob,no_prob,auto_judge_result)
        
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
                "auto_judge_result": sample[9],
            }
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    caculate_dict(samples)