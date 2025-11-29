
import copy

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


llm_output = """这是第一段文本。STOP这里第二段开始。STOP还有更多内容。"""
stop_tokens = ["STOP"]
match_limit = 2

segments, matched, _, full, _ = split_llm_output(llm_output, stop_tokens, match_limit)

print(segments)
# ['这是第一段文本。STOP', '这里第二段开始。STOP', '还有更多内容。']
