import random
import numpy as np
import os
from typing import Iterable, Union, Any
import json
from pathlib import Path

from examples import get_examples,PROMPT_TEMPLATES
EXAMPLES = get_examples()

def load_prompt(data_name, num_shots):
    if not num_shots:
        return []
    return EXAMPLES[data_name][:num_shots]

def set_seed(seed: int = 42):
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def construct_prompt(example, data_name,question, args):
    
    demos = load_prompt(data_name, args.num_shots)
    prompt_temp = PROMPT_TEMPLATES[args.prompt_type]
    splitter = prompt_temp[2]
    input_template, output_template, splitter = (
        prompt_temp[0],
        prompt_temp[1],
        prompt_temp[2],
    )

    if args.prompt_type == "qwen25-math-cot":
        demo_prompt = splitter.join([q + "\n" + a for q, a in demos])
    else:
        demo_prompt = splitter.join(
            [
                input_template.format(input=q) + output_template.format(output=a)
                for q, a in demos
            ]
        )
    context = input_template.format(input=question)
    if len(demo_prompt) == 0:
        full_prompt = context
    else:
        if args.prompt_type == "qwen25-math-cot":
            full_prompt = demo_prompt + splitter + question
            full_prompt = input_template.format(input=full_prompt)
        else:
            full_prompt = demo_prompt + splitter + context
    
    if args.prompt_type == "qwen3-math-cot":
        if args.model_args["enable_thinking"]:
            full_prompt = full_prompt + "<think>\n"
            print(args.model_args["enable_thinking"])
            print("Aaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        else:
            full_prompt = full_prompt + " /no_think\n"
    return full_prompt.strip(" ")


def add_remain_field(sample,example):
    for key in [
            "level",
            "type",
            "unit",
            "solution_type",
            "choices",
            "solution",
            "ques_type",
            "ans_type",
            "answer_type",
            "dataset",
            "subfield",
            "filed",
            "theorem",
            "answer",
        ]:
            if key in example:
                sample[key] = example[key]
    return sample

def get_stop_words(args):
    stop_words = ["</s>", "<|im_end|>", "<|endoftext|>"]
    if args.prompt_type in ["cot"]:
        stop_words.append("\n\nQuestion:")
    if args.prompt_type in ["pal", "tool-integrated", "jiuzhang_tora"]:
        stop_words.extend(["\n\n---", "```output"])
    elif args.prompt_type in ["wizard_zs", "platypus_fs"]:
        stop_words.extend(["Instruction", "Response"])
    elif "jiuzhang" in args.prompt_type:
        stop_words.append("\n\n## Question")
    elif "numina" in args.prompt_type:
        stop_words.append("\n### Problem")
    elif "pure" in args.prompt_type:
        stop_words.append("\n\n\n")
    return stop_words

def load_jsonl(file: Union[str, Path]) -> Iterable[Any]:
    with open(file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except:
                print("Error in loading:", line)
                exit()


def save_jsonl(samples, save_path):
    # ensure path
    folder = os.path.dirname(save_path)
    os.makedirs(folder, exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print("Saved to", save_path)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "0"):
        return False
    else:
        return False

def print_time_exceed_warning(cost_time,input:str=""):
    reason_time_out = 1000
    if cost_time > reason_time_out:
        print("⚠️  time out warning!" + input)