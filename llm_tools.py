from openai import OpenAI
import random
from utils.serve_vllm import completion_request, chat_completion_request
import copy


def _is_ctx_overflow_error(e: Exception) -> bool:
    try:
        # Try to extract the error message from an OpenAI exception
        if hasattr(e, 'response') and hasattr(e.response, 'json'):
            error_info = e.response.json()
            msg = error_info.get("message", "").lower()
        else:
            msg = str(e).lower()

        return (
            "maximum context length" in msg and
            "requested" in msg and
            "tokens" in msg
        )
    except Exception:
        return False


def split_llm_output(llm_output: str, stop_tokens: list[str], match_limit: int):
    """
    Split llm_output according to stop_tokens and match_limit.
    The logic is the same as batched_gpt_chatcompletion_cut_before_match,
    but without any API call.

    Args:
        llm_output (str): The full generated LLM output text.
        stop_tokens (list[str]): Tokens used for matching and splitting.
        match_limit (int): Split once every match_limit matched stop tokens.

    Returns:
        segments: list[str], the split segments.
        matched_tokens_in_order_list: list[list[str]], matched stop tokens for each segment.
        "local_output": fixed identifier.
        llm_output: the original full output text.
        0: dummy token count, since no token_count is available locally.
    """
    slice_text = llm_output
    seen_matches = set()
    match_positions = []
    current_position = 0  # Keep position handling consistent

    # ------- Find the occurrence positions of each stop token -------
    for stop_token in stop_tokens:
        search_pos = current_position
        while True:
            idx_rel = slice_text.find(stop_token, search_pos)
            if idx_rel == -1:
                break
            idx_abs = idx_rel
            if (stop_token, idx_abs) not in seen_matches:
                match_positions.append((stop_token, idx_abs))
                seen_matches.add((stop_token, idx_abs))
            search_pos = idx_rel + len(stop_token)

    # Deduplicate and sort
    match_positions = list({(tok, idx) for tok, idx in match_positions})
    match_positions.sort(key=lambda x: x[1])

    # ------- Split into segments -------
    segments = []
    matched_tokens_in_order_list = []
    matched_tokens_in_order = []

    prev_cut = 0

    for i, (tok, idx) in enumerate(match_positions, start=1):
        matched_tokens_in_order.append(tok)

        # Split once every match_limit stop tokens, including the current token
        if i % match_limit == 0:
            cut_end = idx + len(tok)
            segments.append(slice_text[prev_cut:cut_end])
            matched_tokens_in_order_list.append(copy.deepcopy(matched_tokens_in_order))
            matched_tokens_in_order = []
            prev_cut = cut_end

    # ------- Append the remaining tail -------
    if prev_cut < len(slice_text):
        segments.append(slice_text[prev_cut:])
        matched_tokens_in_order_list.append(copy.deepcopy(matched_tokens_in_order))

    return segments, matched_tokens_in_order_list, "local_output", llm_output, 0


def batched_gpt_chatcompletion_cut_before_match(
    stop_tokens: list[str],
    args,
    messages: list[dict],
    check_every_n_tokens: int = 10,
    **kwargs
):
    model = args.model_name_or_path
    match_limit = args.match_limit

    base_url = "https://api.chatanywhere.tech/v1"
    api_key = "sk-wQe1R9mTFuEFdlpHR6ijP1ISNSqbws6eQ35i7o1h1LVZyNmV"

    if "home" in args.model_name_or_path:
        raise ValueError("only gpt can be used with batched_gpt_chatcompletion_cut_before_match.")

    client = OpenAI(api_key=api_key, base_url=base_url)

    full_output = ""
    token_buffer = []
    match_positions = []

    seen_matches = set()  # {(seq, idx)}

    full_output = ""
    match_positions = []
    current_position = 0  # Track the current position

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            timeout=7200.0,
            **kwargs
        )
    except Exception as e:
        # Return a sentinel value on error so the caller can enter the error branch
        return ["unknown_error"], [["exception"]], "error", str(e), 0

    full_output = response.choices[0].message.content
    out_token = response.usage.completion_tokens
    slice_text = full_output

    for stop_token in stop_tokens:
        search_pos = current_position
        while True:
            idx_rel = slice_text.find(stop_token, search_pos)  # Find the occurrence position of stop_token
            if idx_rel == -1:
                break  # Stop if no further match is found

            idx_abs = idx_rel  # Absolute position in the full text
            if (stop_token, idx_abs) not in seen_matches:
                match_positions.append((stop_token, idx_abs))

            search_pos = idx_rel + len(stop_token)

    match_positions = list({(tok, idx) for tok, idx in match_positions})
    match_positions.sort(key=lambda x: x[1])

    segments = []
    prev_cut = 0
    matched_tokens_in_order_list = []
    matched_tokens_in_order = []
    for i, (tok, idx) in enumerate(match_positions, start=1):
        matched_tokens_in_order.append(tok)
        # Split once every match_limit matches, cutting at the end of the matched token
        if i % match_limit == 0:
            cut_end = idx + + len(tok)
            segments.append(slice_text[prev_cut:cut_end])
            matched_tokens_in_order_list.append(copy.deepcopy(matched_tokens_in_order))
            matched_tokens_in_order = []
            prev_cut = cut_end

    # Append the remaining text as the final segment
    if prev_cut < len(slice_text):
        segments.append(slice_text[prev_cut:])
        matched_tokens_in_order_list.append(copy.deepcopy(matched_tokens_in_order))

    return segments, matched_tokens_in_order_list, "gpt_with_no_reason", full_output, out_token


def batched_stream_completion_cut_before_match(
    stop_tokens: list[str],
    args,
    prompt: str,
    check_every_n_tokens: int = 10,
    **kwargs
):
    model = args.model_name_or_path
    num_of_models = args.num_of_models
    ports = [8000 + i for i in range(num_of_models)]
    urls = [f"http://127.0.0.1:{p}/v1" for p in ports]
    base_url = random.choice(urls)
    api_key = "EMPTY"
    match_limit = args.match_limit

    if "home" not in args.model_name_or_path:
        base_url = "https://api.chatanywhere.tech/v1"
        api_key = "sk-wQe1R9mTFuEFdlpHR6ijP1ISNSqbws6eQ35i7o1h1LVZyNmV"

    client = OpenAI(api_key=api_key, base_url=base_url)

    full_output = ""
    token_buffer = []
    match_positions = []

    max_seq_len = max((len(s) for s in stop_tokens if s), default=1)
    last_scan_from = 0
    seen_matches = set()  # {(seq, idx)}

    last_finish_reason = None

    try:
        response = client.completions.create(
            model=model,
            prompt=prompt,
            stream=True,
            timeout=7200.0,
            **kwargs
        )
        try:
            for chunk in response:
                token = chunk.choices[0].text
                token_buffer.append(token)
                full_output += token
                # print(f"[TOKEN]: {token}", end="", flush=True)

                fr = getattr(chunk.choices[0], "finish_reason", None)
                if fr:
                    last_finish_reason = f"{fr}"

                if len(token_buffer) >= check_every_n_tokens:
                    # Check whether stop sequences appear in full_output
                    start = max(last_scan_from - (max_seq_len - 1), 0)
                    slice_text = full_output[start:]
                    for seq in stop_tokens:
                        search_pos = 0
                        while True:
                            idx_rel = slice_text.find(seq, search_pos)
                            if idx_rel == -1:
                                break

                            idx_abs = start + idx_rel
                            if (seq, idx_abs) not in seen_matches:
                                match_positions.append((seq, idx_abs))
                                seen_matches.add((seq, idx_abs))
                            search_pos = idx_rel + len(seq)

                    last_scan_from = len(full_output)

                    if len(match_positions) >= match_limit:
                        break

                    token_buffer = []  # Clear the buffer and continue streaming

        finally:
            if hasattr(response, "close"):
                try:
                    response.close()
                except Exception:
                    pass

        if len(match_positions) >= match_limit:
            seq_to_cut, match_index = match_positions[match_limit - 1]
            final_output = full_output[:match_index]  # Cut before the last matched token
            finish_reason = "match_limit_reached"
            return final_output, [s for s, _ in match_positions[:match_limit]], finish_reason

        finish_reason = last_finish_reason or "unknown"
        return full_output, [s for s, _ in match_positions], finish_reason

    except Exception as e:
        # Only swallow context-overflow errors and return a sentinel value;
        # reclassify all other exceptions as unknown_error
        if _is_ctx_overflow_error(e):
            finish_reason = "token_max_reached"
            return "context_overflow", str(e), finish_reason
        return "unknown_error", str(e), "unknown_error"
        # raise


def get_answer_response(tree_id, generate_prompt, sample, args):
    get_answer_prompt = generate_prompt + "*** ... Oh, I suddenly got the question's Final Answer: \\boxed"

    if isinstance(sample[2], str):
        target_len = max(len(sample[2]), 29)
    else:
        target_len = 29
    all_text = ""
    all_logits = []
    all_token_usage = 0

    while True:
        question = get_answer_prompt + all_text
        # The OpenAI API supports returning probabilities for at most about 30 tokens,
        # so the result must be generated in multiple chunks
        comp_resp = completion_request(
            question=question,
            args=args,
            tree_id=tree_id,
            model_id=args.model_name_or_path,
            need_get_next_token_prob=True,
            stop_tokens=["\n", "\n\n", ".", "***"],
            max_tokens=25,
            n_sampling=1,
            use_verify_model=True
        )
        all_text += comp_resp["texts"][0][0]
        all_logits.extend(comp_resp["logits"][0])
        gen_tokens = comp_resp["usage"].completion_tokens
        all_token_usage += gen_tokens

        if gen_tokens < 24 or all_token_usage >= target_len:
            break
    top_probs = all_logits
    for prob_idx, top in enumerate(top_probs):
        sorted_top = sorted(top.items(), key=lambda x: x[1], reverse=True)[:5]
        top_probs[prob_idx] = dict(sorted_top)

    return all_text, top_probs


REQUEST = '''
You are given a math question, a model's boxed answer, and the ground-truth.
If the boxed answer is mathematically correct, output True. Otherwise, output False.
Only compare the final answer. Reply with one word: True or False.
Example Input:
Question: The set of points \\((x,y,z)\\) that satisfy  
\\[2x = 3y = -z\\]  
is a line. The set of points \\((x,y,z)\\) that satisfy  
\\[6x = -y = -4z\\]  
is another line. Find the angle between these lines, in degrees.

Response:  
*** We can get the question's Final Answer: \\(\\boxed\\{90\\}\\).  

ground_truth: \\(90^\\circ\\)
Output:
True  

Example Input:
Question: 
Xenia and Sergey play the following game. Xenia thinks of a positive integer $N$ not exceeding 5000. Then she fixes 20 distinct positive integers $a_{1}, a_{2}, \ldots, a_{20}$ such that, for each $k=1,2, \ldots, 20$, the numbers $N$ and $a_{k}$ are congruent modulo $k$. By a move, Sergey tells Xenia a set $S$ of positive integers not exceeding 20 , and she tells him back the set $\left\{a_{k}: k \in S\right\}$ without spelling out which number corresponds to which index. How many moves does Sergey need to determine for sure the number Xenia thought of?

Response:  
*** We can get the question's Final Answer: \\boxed{1} ***$$

ground_truth:  
2
Output:
False

'''
REQUEST_INPUT = "Now process the following new input:\nQuestion: {question}\n\nResponse: {partial_response} \n\nground_truth: {ground_truth}/no_think"


def llm_judge_once(question: str,
                   ground_truth: str,
                   partial_response: str,
                   args,
                   *,
                   max_tokens: int = 10,
                   prob_threshold: float = 0.3,
                   tree_id: int = 0):
    """
    Call the model to make a True/False judgment based on predict_ans and ground_truth,
    and compute the corresponding True/False probabilities.

    Returns: (judge, yes_prob, no_prob, chat_resp)
      - judge: "True" / "False" / "Error"
      - yes_prob/no_prob: accumulated probabilities before reaching the threshold
      - chat_resp: raw response (including logits), used for debugging/logging
    """
    # Use the global REQUEST / REQUEST_INPUT defined above

    if not getattr(args, "need_llm_judge", False):
        return "Error", 0.0, 0.0, {"info": "llm_judge is disabled by args.need_llm_judge"}
    
    verify_text = REQUEST + REQUEST_INPUT.format(question=question,
                                                 ground_truth=ground_truth,
                                                 partial_response=partial_response)
    messages = [{"role": "user", "content": verify_text}]

    # Build request arguments to stay consistent with the rest of the project
    kwargs = dict(
        question=messages,
        args=args,
        tree_id=tree_id,
        n_sampling=1,
        timeout_sec=3600,
        need_get_next_token_prob=True,
        next_token=["True", "true", "False", "false", " True", " true", " False", " false"],
        max_tokens=max_tokens,
        # use_chat=False, stop_tokens=None, next_token=["Yes","No"], ...
    )

    try:
        chat_resp = chat_completion_request(use_verify_model=True, **kwargs)
    except Exception as e:
        # Any request failure is treated as Error
        return "Error", 0.0, 0.0, {"error": str(e)}

    # Read logits and accumulate True/False probabilities
    try:
        yes_prob = 0.0
        no_prob = 0.0
        k = 0
        # In some implementations: logits[sampling_idx][step_idx] -> {token: prob}
        steps = chat_resp["logits"][0] if "logits" in chat_resp else []
        limit = min(max_tokens, len(steps))

        while (k < limit) and (yes_prob + no_prob < prob_threshold):
            prob_map = dict(steps[k])
            yes_prob += prob_map.get("True", 0.0) + prob_map.get("true", 0.0) + prob_map.get(" True", 0.0) + prob_map.get(" true", 0.0)
            no_prob += prob_map.get("False", 0.0) + prob_map.get(" False", 0.0) + prob_map.get("false", 0.0) + prob_map.get(" false", 0.0)
            k += 1

        if (yes_prob + no_prob) > prob_threshold:
            judge = "True" if yes_prob > no_prob else "False"
        else:
            judge = "Error"

        return judge, float(yes_prob), float(no_prob), chat_resp["texts"][0][0]

    except Exception as e:
        # Parsing failure is also treated as Error
        return "Error", 0.0, 0.0, {"error": f"parse_logits_failed: {e}"}