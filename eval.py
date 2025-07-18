# math_inference/eval.py
from __future__ import annotations
import argparse, importlib, sys
# ------- 1) 先只解析 eval_type -------
head_parser = argparse.ArgumentParser(add_help=False)
head_parser.add_argument(
    "eval_type",
    choices=["cot", "llm-reasoner"],
    help="选择评测方式:cot=普通推理,llm-reasoner=搜索推理",
)
head_args, remaining_argv = head_parser.parse_known_args()

MODULE_MAP = {
    "cot":  "evaluate", 
    "llm-reasoner": "llmreasoner_evaluate", 
}
mod = importlib.import_module(MODULE_MAP[head_args.eval_type])
mod.main(remaining_argv)
