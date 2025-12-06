from openai import OpenAI
import random
from utils.serve_vllm import completion_request,chat_completion_request
import copy

def _is_ctx_overflow_error(e: Exception) -> bool:
    try:
        # 尝试从 OpenAI 异常中提取 message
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
    根据 stop_tokens 和 match_limit 对 llm_output 切分。
    逻辑与 batched_gpt_chatcompletion_cut_before_match 相同，只是去掉 API 调用。
    
    Args:
        llm_output (str): 已经生成好的完整 LLM 输出文本
        stop_tokens (list[str]): 匹配切分用的 token 列表
        match_limit (int): 每 match_limit 个 stop_token 切一刀

    Returns:
        segments: list[str] 分段结果
        matched_tokens_in_order_list: list[list[str]] 每段对应匹配到的 stop_tokens
        "local_output": 固定标识
        llm_output: 原始完整文本
        0: dummy token 数（因为本地没有 token_count）
    """
    slice_text = llm_output
    seen_matches = set()
    match_positions = []
    current_position = 0  # 用于保持一致性

    # ------- 找每个 stop_token 的出现位置 -------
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

    # 去重 & 排序
    match_positions = list({(tok, idx) for tok, idx in match_positions})
    match_positions.sort(key=lambda x: x[1])

    # ------- 切片 -------
    segments = []
    matched_tokens_in_order_list = []
    matched_tokens_in_order = []

    prev_cut = 0

    for i, (tok, idx) in enumerate(match_positions, start=1):
        matched_tokens_in_order.append(tok)

        # 每 match_limit 个 stop_token 切一刀（包含该 stop_token）
        if i % match_limit == 0:
            cut_end = idx + len(tok)
            segments.append(slice_text[prev_cut:cut_end])
            matched_tokens_in_order_list.append(copy.deepcopy(matched_tokens_in_order))
            matched_tokens_in_order = []
            prev_cut = cut_end

    # ------- 收尾 -------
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
    current_position = 0  # 跟踪当前位置

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            timeout=7200.0,
            **kwargs
        )
    except Exception as e:
        # 出错时返回一个标记，让上层走 error 分支
        return ["unknown_error"], [["exception"]], "error", str(e), 0
    
    full_output = response.choices[0].message.content
    out_token = response.usage.completion_tokens
    slice_text = full_output

    for stop_token in stop_tokens:
        search_pos = current_position
        while True:
            idx_rel = slice_text.find(stop_token, search_pos)  # 查找stop_token的出现位置
            if idx_rel == -1:
                break  # 如果没有找到，跳出循环

            idx_abs = idx_rel  # 获取绝对位置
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
        # 每凑够 match_limit 个匹配就切一刀；切在“该匹配词末尾”
        if i % match_limit == 0:
            cut_end = idx + + len(tok) 
            segments.append(slice_text[prev_cut:cut_end])
            matched_tokens_in_order_list.append(copy.deepcopy(matched_tokens_in_order))
            matched_tokens_in_order = []
            prev_cut = cut_end

    # 收尾：把剩余内容追加为最后一段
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
                    # print("\n[DEBUG] Checking for matches...")
                    # 检查 seqs 是否在 full_output 中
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
                        

                    token_buffer = []  # 清空 buffer，继续流式收集
        
        finally:
            if hasattr(response, "close"):
                try:
                    response.close()
                except Exception:
                    pass
        
        if len(match_positions) >= match_limit:
            seq_to_cut, match_index = match_positions[match_limit - 1]
            final_output = full_output[:match_index]  # 截断在最后一个匹配词前
            finish_reason = "match_limit_reached"
            return final_output, [s for s, _ in match_positions[:match_limit]], finish_reason
        
        finish_reason = last_finish_reason or "unknown"
        return full_output, [s for s, _ in match_positions], finish_reason
        
    except Exception as e:
        # 只有“上下文超长”被吞掉并用哨兵值返回；其余异常全部抛出
        if _is_ctx_overflow_error(e):
            finish_reason = "token_max_reached"
            return "context_overflow", str(e), finish_reason
        return "unknown_error", str(e), "unknown_error"
        #raise 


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
        # 由于openAI的api最多支持返回30个token的prob，所以必须分组返回
        comp_resp = completion_request(
            question=question,
            args=args,
            tree_id=tree_id,
            model_id=args.model_name_or_path,
            need_get_next_token_prob=True,
            stop_tokens=["\n", "\n\n",".","***"],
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
    for prob_idx,top in enumerate(top_probs):
        sorted_top = sorted(top.items(), key=lambda x: x[1], reverse=True)[:5]
        top_probs[prob_idx] = dict(sorted_top)

    return all_text, top_probs


REQUEST='''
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
    依据 predict_ans 与 ground_truth 调用模型做 Yes/No 判定，并计算 yes/no 概率。
    返回: (judge, yes_prob, no_prob, chat_resp)
      - judge: "True" / "False" / "Error"
      - yes_prob/no_prob: 汇总到达阈值前的概率
      - chat_resp: 原始响应(含 logits),用于调试/记录
    """
    # 依赖你上面定义的全局 REQUEST / REQUEST_INPUT
    verify_text = REQUEST + REQUEST_INPUT.format(question=question,
                                                 ground_truth=ground_truth,
                                                 partial_response=partial_response)
    messages = [{"role": "user", "content": verify_text}]
    
    if "lama" in args.model_name_or_path:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a rigorous verifier. Given a math/logic question, a model's answer "
                    "(boxed), and the ground truth, you will output only True or False, nothing else."
                )
            },
            {
                "role": "user",
                "content": (
                    "Question: {question}\n"
                    "Response: {partial_response}\n"
                    "Ground truth: {ground_truth}\n\n"
                    "Output:"
                ).format(
                    question = question,
                    partial_response = partial_response,
                    ground_truth = ground_truth
                )
            }
        ]
        

    # 组装请求参数（保持与你项目里一致）
    kwargs = dict(
        question=messages,
        args=args,
        tree_id=tree_id,                 # 若不需要可设为 0 或省略
        n_sampling=1,
        timeout_sec=3600,
        need_get_next_token_prob=True,
        next_token=["True","true","False","false"," True"," true"," False"," false"],
        max_tokens=max_tokens,
        # use_chat=False, stop_tokens=None, next_token=["Yes","No"], ...
    )

    try:
        chat_resp = chat_completion_request(use_verify_model=True,**kwargs)
    except Exception as e:
        # 调用失败一律视作 Error
        return "Error", 0.0, 0.0, {"error": str(e)}

    # 读取 logits 并累计 yes/no 概率
    try:
        yes_prob = 0.0
        no_prob = 0.0
        k = 0
        # 有些实现 logits 结构：logits[采样索引][步索引] -> {token: prob}
        steps = chat_resp["logits"][0] if "logits" in chat_resp else []
        limit = min(max_tokens, len(steps))

        while (k < limit) and (yes_prob + no_prob < prob_threshold):
            prob_map = dict(steps[k])
            yes_prob += prob_map.get("True", 0.0) + prob_map.get("true", 0.0) + prob_map.get(" True", 0.0) + prob_map.get(" true", 0.0)
            no_prob  += prob_map.get("False", 0.0)  + prob_map.get(" False", 0.0) + prob_map.get("false", 0.0)  + prob_map.get(" false", 0.0)
            k += 1

        if (yes_prob + no_prob) > prob_threshold:
            judge = "True" if yes_prob > no_prob else "False"
        else:
            judge = "Error"

        return judge, float(yes_prob), float(no_prob), chat_resp["texts"][0][0]

    except Exception as e:
        # 解析失败也视作 Error
        return "Error", 0.0, 0.0, {"error": f"parse_logits_failed: {e}"}


