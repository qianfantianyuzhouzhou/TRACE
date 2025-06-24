from vllm.entrypoints.openai.api_server import run_server
from openai import OpenAI
import asyncio
from argparse import PARSER
from typing import Union,Optional
import itertools, random

MODEL_NAME: str           = "/home/lijiakun25/models/Qwen2.5-3b-Instruct"  # HF 仓库名或本地路径
TENSOR_PARALLEL: int      = 2        # 用几张 GPU；1=单卡
HOST: str                 = "0.0.0.0"  # 监听地址（局域网可访问）
PORT: int                 = 8000     # HTTP 端口
MAX_BATCH_TOKENS: int     = 4096     # 每个批次 token 上限
GPU_MEM_UTIL: float | None = None    # 0–1，None 代表默认
API_KEY: str | None        = None    # 若需鉴权填字符串；None=关闭鉴权

BASE_PORT = 8000

# CUDA_VISIBLE_DEVICES=0,1 \
# python -m vllm.entrypoints.openai.api_server \
#   --model /home/lijiakun25/models/Qwen2.5-3b-Instruct \
#   --tensor-parallel-size 2 \
#   --host 0.0.0.0 \
#   --port 8000 \
#   --max-batch-tokens 4096 \
#   --trust-remote-code

def client_demo():
    client = OpenAI(
        api_key="EMPTY",
        base_url="http://127.0.0.1:8000/v1",
    )

    messages = [
        {"role": "system", "content": "你是一位中文助手。"},
        {"role": "user",   "content": "用一句话解释 continuous batching 的原理"},
    ]
    resp = client.chat.completions.create(
        model="/home/lijiakun25/models/Qwen2.5-3b-Instruct",
        messages=messages,
        temperature=0.2,
        stream=False,        # TRUE 可改成流式返回
    )

    print(resp.choices[0].message.content)

# question 可能是 list[str], str分别处理。 list[dict], list[list[dict]]交给completion_chat_request处理
def completion_request(
    question: Union[str, list],
    args,
    use_chat: bool = False,
    model_id: str = MODEL_NAME,
    stop_tokens: Optional[Union[str, list]] = None,
    n_sampling: int=1,
    get_next_token_logits: float=1,
    next_token: list[str] = ["Yes", "No"],
    need_get_next_token_prob: bool = False,
    temp: float = 0.6,
):
    if isinstance(question, str):
        questions = [question]
    elif isinstance(question, list):
        # chat 格式在此处直接抛给外部处理
        questions = question
        if use_chat or (questions and isinstance(questions[0], dict)):
            raise ValueError(
                "检测到 Chat 格式，请调用 completion_chat_request()"
            )
    else:
        raise TypeError("`question` must be str or list[str].")
    assert isinstance(questions,list)

    if n_sampling > 1:
        temp = max(temp, 0.9)

    if stop_tokens is None:
        stop_list: list[str] | None = None
    elif isinstance(stop_tokens, str):
        stop_list = [stop_tokens]
    else:  # list[str]
        stop_list = list(stop_tokens)
    
    num_of_models = args.num_of_models
    ports = [BASE_PORT + i for i in range(num_of_models)]
    urls = [f"http://127.0.0.1:{p}/v1" for p in ports]
    base_url = random.choice(urls)
    client = OpenAI(
        api_key="EMPTY",
        base_url=base_url,
    )

    texts_out: list | None = []           # 每个 prompt 一个条目
    logits_out: list | None = None
    if need_get_next_token_prob:
        logits_out = []
        texts_out = None
        for prompt in questions:
            resp = client.completions.create(
                model=model_id,
                prompt=prompt,
                max_tokens=1,
                temperature=0.0,                # 取模型分布，不做采样
                logprobs=5,  # 要多少 top-k
                echo=False,
                stop=stop_list,
            )
            choice = resp.choices[0]
            top_dict = choice.logprobs.top_logprobs[0]
            if next_token:
                filtered = {tok: float("%.6f" % (2.718281828**lp))
                            for tok, lp in top_dict.items()
                            if tok.strip() in next_token}
            else:
                filtered = {tok: float("%.6f" % (2.718281828**lp))
                            for tok, lp in top_dict.items()}
            logits_out.append(filtered)
        print(logits_out)
    else:
        for prompt in questions:
            resp = client.completions.create(
                model=model_id,
                prompt=prompt,
                max_tokens=4096,
                temperature=temp,
                n=n_sampling,
                stop=stop_list,
            )
            # n_sampling == 1 -> 单条字符串
            if n_sampling == 1:
                texts_out.append(resp.choices[0].text.strip())
            else:
                # 多采样：每个 prompt 对应一个字符串列表
                texts_out.append(
                    [c.text.strip() for c in resp.choices]
                )
    return {
        "texts": texts_out,
        "logits": logits_out,
    }





if __name__ == "__main__":
    client_demo()