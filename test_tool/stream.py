from openai import OpenAI

def batched_stream_completion_cut_before_match(
    seqs: list[str],
    match_limit: int = 3,
    model: str = "/home/lijiakun25/models/Qwen3-8b",
    base_url: str = "http://localhost:8000/v1",
    prompt: str = "Write about the future of artificial intelligence.",
    check_every_n_tokens: int = 5
):
    
    full_output = ""
    token_buffer = []
    match_positions = []
    client = OpenAI(
    base_url="http://localhost:8000/v1",  # 你自己的 local API 地址
    api_key="your-key"
)
    response = client.completions.create(
        model=model,
        prompt=prompt,
        temperature=0.7,
        max_tokens=1000,
        stream=True
    )

    try:
        for chunk in response:
            if 'choices' in chunk:
                token = chunk.choices[0].text
                token_buffer.append(token)
                full_output += token
                print(f"[TOKEN]: {token}", end="", flush=True)

                if len(token_buffer) >= check_every_n_tokens:
                    print("\n[DEBUG] Checking for matches...")
                    # 检查 seqs 是否在 full_output 中
                    for seq in seqs:
                        search_start = 0
                        while True:
                            idx = full_output.find(seq, search_start)
                            if idx == -1:
                                break
                            match_positions.append((seq, idx))
                            search_start = idx + len(seq)

                    if len(match_positions) >= match_limit:
                        # 找到第 n 个匹配的位置，返回之前的内容（不含匹配词）
                        _, match_index = match_positions[match_limit - 1]
                        final_output = full_output[:match_index]
                        return final_output, [s for s, _ in match_positions[:match_limit]]

                    token_buffer = []  # 清空 buffer，继续流式收集
    except Exception as e:
        print("Error during stream:", e)

    return full_output, [s for s, _ in match_positions]

if __name__ == "__main__":
    seqs = ["AI", "\n\n"]
    output, matched = batched_stream_completion_cut_before_match(
        seqs=seqs,
        match_limit=2,
        check_every_n_tokens=8
    )

    print("\n--- Final Output ---\n", output)
    print("--- Matched ---\n", matched)
