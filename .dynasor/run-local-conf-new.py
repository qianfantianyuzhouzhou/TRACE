import argparse
from tqdm import tqdm
from utils import save_json, load_dataset, set_seed, calculate_average_max_prob_from_logprobs # Keeping original import for now, will replace its usage
from dynasor.core.evaluator import (
    extract_answer,
    strip_string,
    math_equal,
    extract_first_boxed_answer,
)

import os
import json
import time
import sys
import torch
import torch.nn.functional as F
from vllm.outputs import CompletionOutput
from typing import Any, Dict, List
from nltk import ngrams
from collections import Counter

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import pdb

import math
import numpy as np
import random

def set_seeds(seed=42):
    # Set Python built-in random seed
    random.seed(seed)

    # Set NumPy random seed
    np.random.seed(seed)

    # Set PyTorch CPU random seed
    torch.manual_seed(seed)

    # If using GPU (especially CUDA)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)      # Set seed for current GPU
        torch.cuda.manual_seed_all(seed)      # Also effective for multi-GPU

        # For better reproducibility, enable cudnn determinism mode
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Optional: Set generator (for DataLoader with multi-threading)
    g = torch.Generator()
    g.manual_seed(seed)

def parse_args():
    parser = argparse.ArgumentParser(description="Token Deprivation Experiment")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["amc23", "aime24", "GPQADiamond", "math500", "gsm8k", "gpqa"],
        help="Dataset to use (amc23 or aime24 or math500 or gsm8k or gpqa)",
    )
    parser.add_argument(
        "--output", type=str, default="", help="Path to output results file"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        help="Name or path of the model to use",
    )
    parser.add_argument(
        "--probe",
        type=str,
        default="... Oh, I suddenly got the answer to the whole problem, **Final Answer**\n\n\\[ \\boxed{",
        help="probe the LLM to output the answer in the format of boxed{...}",
    )
    parser.add_argument(
        "--probe-tokens", type=int, default=32, help="Number of tokens in probe"
    )

    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000/v1",
        help="URL of the model to use",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="token-abc123",
        help="API key of the model to use",
    )
    parser.add_argument(
        "--start", type=int, default=0, help="Start index of the question"
    )
    parser.add_argument(
        "--end", type=int, default=10000, help="End index of the question"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="Maximum number of tokens per request",
    )
    parser.add_argument(
        "--step", type=int, default=32, help="Step size for token budget"
    )
    parser.add_argument(
        "--num-trials", type=int, default=8, help="Number of trials per question"
    )

    parser.add_argument(
        "--temperature", type=float, default=0.6, help="Sampling temperature"
    )
    parser.add_argument("--top-p", type=float, default=0.95, help="Top p for sampling")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    return parser.parse_args()


def calculate_confidence_metrics(logprobs_list: List[Dict[int, Any]]) -> Dict[str, float]:
    num_tokens = len(logprobs_list)
    start_index = 0  
    end_index = num_tokens 

    # Initialize accumulators for different metrics
    sampled_probs = []
    sampled_logprobs = []
    entropies = []
    top_k_prob_sums = [] # For pred_conf_5

    for i in range(start_index, end_index):
        # Ensure index is valid and corresponding logprobs entry is not empty
        if i < len(logprobs_list) and logprobs_list[i]:
            logprobs = logprobs_list[i] # logprobs is a dictionary of Logprob objects
            # Extract probabilities from logprobs
            probs = [math.exp(logprob.logprob) for logprob in logprobs.values()]
            sampled_probs.append(probs)
            sampled_logprobs.append([logprob.logprob for logprob in logprobs.values()])
            if probs:
                # Calculate entropy for the current token
                entropy = -sum(p * math.log(p) for p in probs if p > 0)
                entropies.append(entropy)

                # Calculate top-k probability sum (for pred_conf_5)
                k = min(5, len(probs))
                top_k_probs = sorted(probs, reverse=True)[:k]
                top_k_prob_sum = sum(top_k_probs)
                top_k_prob_sums.append(top_k_prob_sum)
            else:
                entropies.append(0.0)  # If no probabilities, entropy is 0
                top_k_prob_sums.append(0.0)  # If no probabilities, top-k sum is 0
                     
    results = {}
    # pred_conf_0: Arithmetic Mean of Sampled Token Probabilities
    # Represents the average "certainty" of the model at each step for the token it chose.
    pred_conf_0 = np.mean([probs[0] for probs in sampled_probs]) if sampled_probs else 0.0
    # pred_conf_1: Geometric Mean of Sampled Token Probabilities
    # More sensitive to low values; if any single token has a very low probability,
    # the geometric mean will be significantly pulled down.
    # Calculated as exp(average of logprobs).
    pred_conf_1 = np.exp(np.mean([logprobs[0] for logprobs in sampled_logprobs])) if sampled_logprobs else 0.0
    # pred_conf_2: Minimum Sampled Token Probability
    # Directly addresses the "weakest link" problem. A single very uncertain step
    # will result in a low confidence score.
    pred_conf_2 = np.min([probs[0] for probs in sampled_probs]) if sampled_probs else 0.0
    # pred_conf_3: Average Token Entropy (normalized to be a confidence score)
    # Entropy quantifies uncertainty. Lower entropy means higher certainty.
    # We normalize it to be between 0 and 1, where 1 is highest confidence.
    pred_conf_3 = 1 - (np.mean(entropies) / np.log(len(logprobs_list[0]))) if entropies else 0.0

    # pred_conf_4: Normalized Sequence Log-Likelihood (Raw Average Logprob)
    # This is the average log-probability of the tokens generated.
    # Higher (less negative) values indicate a more probable sequence.
    # This is a fundamental metric in language modeling.
    pred_conf_4 = np.mean([logprobs[0] for logprobs in sampled_logprobs]) if sampled_logprobs else 0.0
    # Note: This value will be negative. Higher (closer to 0) indicates higher confidence.

    # pred_conf_5: Average Top-K Probability Sum
    # Measures how much probability mass is concentrated within the top-K predicted tokens at each step.
    # If the sum of probabilities for the top-K tokens is high, it means the model is confident
    # about its top few choices.
    pred_conf_5 = np.mean(top_k_prob_sums) if top_k_prob_sums else 0.0

    # pred_conf_6: Average Max Probability
    # This is the average of the maximum probabilities assigned to the top token at each step.
    pred_conf_6 = np.mean([max(probs) for probs in sampled_probs])

    # pred_conf_7: Average Max Logprob
    # This is the average of the maximum log probabilities assigned to the top token at each step
    pred_conf_7 = np.mean([max(logprobs) for logprobs in sampled_logprobs])

    # pred_conf_8: perplexity
    # Perplexity is a measure of how well a probability distribution predicts a sample.
    # Lower perplexity indicates better predictive performance.
    if sampled_logprobs:
        perplexity = np.exp(-np.mean([logprobs[0] for logprobs in sampled_logprobs]))
    else:
        perplexity = float('inf')
    pred_conf_8 = perplexity

    # pred_conf_9 : UQ
    # Uncertainty quantification (UQ) can be calculated as the standard deviation of the sampled probabilities.
    pred_conf_9 = np.std([probs[0] for probs in sampled_probs]) if sampled_probs else 0.0

    results = {
        "pred_conf_0": pred_conf_0,
        "pred_conf_1": pred_conf_1,
        "pred_conf_2": pred_conf_2,
        "pred_conf_3": pred_conf_3,
        "pred_conf_4": pred_conf_4,
        "pred_conf_5": pred_conf_5,
        "pred_conf_6": pred_conf_6,
        "pred_conf_7": pred_conf_7,
        "pred_conf_8": pred_conf_8,
        "pred_conf_9": pred_conf_9,
    }

    return results


def execute_question(
    llm,
    prompts,
    prompt_id,
    targets,
    tokenizer,
    max_tokens=[2048],
    probe=None,
    probe_tokens=10,
    num_trials=10,
    output_dir=None,
    top_p=0.95,
    temperature=0.6,
):
    results = []
    current_prompts = []
    completions = []
    len_prompts = len(prompts)
    for prompt in prompts:
        current_prompts.extend([prompt] * num_trials)
    for i in tqdm(range(len(max_tokens)), desc="Executing questions"):
        # print(f"Executing question {i} with max tokens {max_tokens[i]}")

        # Track which trials are finished
        if i == 0:
            is_finished = [False] * (num_trials * len_prompts)
            sampling_params = SamplingParams(
                max_tokens=max_tokens[i],
                top_p=top_p,
                temperature=temperature
            )
            responses = llm.generate(
                current_prompts,
                sampling_params,
                use_tqdm=False
            )
        else:
            remaining_tokens = max_tokens[i] - max_tokens[i - 1]
            current_prompts = [
                current_prompt + completion[0]
                for current_prompt, completion in zip(current_prompts, completions)
            ]
            # Only generate for unfinished trials
            batch_prompts = []
            for prompt, finished in zip(current_prompts, is_finished):
                if not finished:
                    batch_prompts.append(prompt)

            sampling_params = SamplingParams(
                max_tokens=remaining_tokens,
                top_p=top_p,
                temperature=temperature
            )
            responses = llm.generate(
                batch_prompts,
                sampling_params,
                use_tqdm=False
            )

        round_results = []
        activate_cnt = 0
        completions = []
        for prompt_idx in range(len_prompts):
            for trial in range(num_trials):
                global_trail_idx = prompt_idx * num_trials + trial
                if is_finished[global_trail_idx]:
                    completions.append(("", None))  # Empty completion for finished trials
                else:
                    response = responses[activate_cnt]
                    activate_cnt += 1
                    if response is None:
                        completions.append(("", None))
                    else:
                        text = response.outputs[0].text
                        finish_reason = response.outputs[0].finish_reason
                        completions.append((text, finish_reason))
                        # Update finished status if LLM completed naturally
                        if finish_reason != "length":
                            is_finished[global_trail_idx] = True

            # Save results for this round
            round_result = {
                "round": i,
                "problem_id": prompt_id[prompt_idx],
                "max_tokens": max_tokens[i],
                "new_tokens": [completion[0] for completion in completions[prompt_idx*num_trials:(prompt_idx+1)*num_trials] ],
                "finish_reasons": [completion[1] for completion in completions[prompt_idx*num_trials:(prompt_idx+1)*num_trials] ],
                "is_finished": is_finished[prompt_idx*num_trials:(prompt_idx+1)*num_trials],
                "target": targets[prompt_idx],
            }
            round_results.append(round_result)

        # Generate and save probed responses
        probe_prompts = [
            current_prompt + completion[0] + probe
            for current_prompt, completion in zip(current_prompts, completions)
        ]
        
        batch_prompts = []
        for prompt, finished in zip(probe_prompts, is_finished):
            if not finished:
                batch_prompts.append(prompt)

        sampling_params = SamplingParams(
            max_tokens=probe_tokens,
            top_p=top_p,
            temperature=temperature,
            logprobs=5,  # Enable logprobs to calculate probabilities
        )
        raw_probe_responses = llm.generate(
            batch_prompts,
            sampling_params,
            use_tqdm=False
        )

        probe_responses = []
        probe_confs = [] # This will now store dictionaries of confidence scores
        activate_cnt = 0
        for global_trail_idx in range(len_prompts * num_trials):
            if not is_finished[global_trail_idx]:
                probe_responses.append(raw_probe_responses[activate_cnt].outputs[0].text)
                # Call the new function to get multiple confidence metrics
                # print(f"logprobs for probe response {activate_cnt}: {raw_probe_responses[activate_cnt].outputs[0].logprobs}")
                # a list of 20 dictionaries, each dictionary contains logprobs for each token
                # e.g. [{1526: Logprob(logprob=0.0, rank=1, decoded_token=' through'), 2: Logprob(logprob=-inf, rank=2, decoded_token='#'), 0: Logprob(logprob=-inf, rank=3, decoded_token='!'), 3: Logprob(logprob=-inf, rank=4, decoded_token='$'), 1: Logprob(logprob=-inf, rank=5, decoded_token='"')}]
                probe_confs.append(calculate_confidence_metrics(
                    raw_probe_responses[activate_cnt].outputs[0].logprobs
                ))
                activate_cnt += 1
            else:
                probe_responses.append("")
                # For finished trials, confidence metrics are not applicable for the probe
                # or can be set to 0 or None, depending on how you want to handle it.
                # For consistency in data structure, we'll append a dictionary of zeros.
                probe_confs.append({f"pred_conf_{i}": 0.0 for i in range(6)})


        for prompt_idx in range(len_prompts):
            is_corrects = []
            is_corrects_original = []
            for trial in range(num_trials):
                global_trail_idx = prompt_idx * num_trials + trial
                if is_finished[global_trail_idx]:
                    finished_result = extract_answer(
                        current_prompts[global_trail_idx] + completions[global_trail_idx][0], "aime24"
                    )
                    is_corrects.append(math_equal(finished_result, targets[prompt_idx]))

                else:
                    probe_result = extract_first_boxed_answer(
                        probe_prompts[global_trail_idx] + probe_responses[global_trail_idx],
                        "aime24",
                    )
                    is_corrects.append(math_equal(probe_result, targets[prompt_idx]))

                is_corrects_original.append(
                    math_equal(
                        extract_answer(
                            current_prompts[global_trail_idx] + completions[global_trail_idx][0], "aime24"
                        ),
                        targets[prompt_idx],
                    )
                )

            round_results[prompt_idx]["probe_responses"] = probe_responses[prompt_idx*num_trials:(prompt_idx+1)*num_trials]
            round_results[prompt_idx]["is_corrects"] = is_corrects
            round_results[prompt_idx]["is_corrects_original"] = is_corrects_original
            # Store the list of confidence dictionaries
            round_results[prompt_idx]["probe_confs"] = probe_confs[prompt_idx*num_trials:(prompt_idx+1)*num_trials]

        # Save results for this round to a file
        if output_dir:
            round_filename = (
                f"{output_dir}/question_{prompt_id[0]}-{prompt_id[-1]}_tokens_{max_tokens[i]}.json"
            )
            save_json(round_results, round_filename)


def main():
    args = parse_args()
    set_seed(args.seed)
    data = load_dataset(args.dataset)

    num_trials = args.num_trials  # Number of trials per question

    import os
    from datetime import datetime

    if args.output:
        output_dir = args.output
        os.makedirs(output_dir, exist_ok=True)
    else:
        # Create output directory with model name, dataset, parameters and date
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        model_name = args.model.replace("/", "-")
        output_dir = f"results/{model_name}_{args.dataset}_step{args.step}_max{args.max_tokens}_trials{args.num_trials}_{timestamp}"
        os.makedirs(output_dir, exist_ok=True)
    
    print("\nInitializing vLLM LLM engine...")
    # Ensure CUDA_VISIBLE_DEVICES is set if running on a multi-GPU system
    # If not set, os.environ.get will return None, handle it gracefully.
    available_gpus_str = os.environ.get('CUDA_VISIBLE_DEVICES')
    if available_gpus_str:
        available_gpus = available_gpus_str.split(',')
        tensor_parallel_size = len(available_gpus)
    else:
        # Default to 1 if CUDA_VISIBLE_DEVICES is not set (e.g., single GPU or CPU)
        tensor_parallel_size = 1
        print("Warning: CUDA_VISIBLE_DEVICES not set. Assuming single GPU or CPU execution.")

    model = LLM(
        model=args.model,
        tensor_parallel_size=tensor_parallel_size,
        dtype="bfloat16",
        max_model_len=args.max_tokens + 8000, # Increased max_model_len to accommodate long contexts
        gpu_memory_utilization=0.9,
        trust_remote_code=True, 
    )
    print("vLLM LLM engine initialized successfully.")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"Successfully loaded tokenizer: {args.model}")

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            print("Warning: Model has no pad_token or eos_token. Added custom [PAD] token.")

        print(f"Tokenizer using pad_token_id: {tokenizer.pad_token_id}")

    prompts = []
    targets = []
    prompt_id = []
    for problem_id, item in enumerate(data):
        if problem_id < args.start:
            continue
        if problem_id >= args.end:
            break
        target = strip_string(item["answer"])
        targets.append(target)
        messages = [
            {"role": "system", "content": 'Please reason step by step, and put your final answer within \\boxed{}.'},
            {"role": "user", "content": item['problem']}
        ]
        formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(formatted_prompt)
        prompt_id.append(problem_id)
        
    token_budgets = list(range(args.step, args.max_tokens + args.step, args.step))
    execute_question(
        llm=model,
        prompts=prompts,
        prompt_id=prompt_id,
        targets=targets,
        tokenizer=tokenizer,
        max_tokens=token_budgets,
        probe=args.probe,
        probe_tokens=args.probe_tokens,
        num_trials=num_trials,
        output_dir=output_dir,
        top_p=args.top_p,
        temperature=args.temperature,
    )

    print("Saved results to", output_dir)


if __name__ == "__main__":
    main()
