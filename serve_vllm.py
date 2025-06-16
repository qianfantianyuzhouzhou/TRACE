from vllm.entrypoints.openai.api_server import run_server
from openai import OpenAI
import asyncio
from argparse import PARSER
from typing import Union,Optional

MODEL_NAME: str           = "/home/lijiakun25/models/Qwen2.5-3b-Instruct"  # HF 仓库名或本地路径
TENSOR_PARALLEL: int      = 2        # 用几张 GPU；1=单卡
HOST: str                 = "0.0.0.0"  # 监听地址（局域网可访问）
PORT: int                 = 8000     # HTTP 端口
MAX_BATCH_TOKENS: int     = 4096     # 每个批次 token 上限
GPU_MEM_UTIL: float | None = None    # 0–1，None 代表默认
API_KEY: str | None        = None    # 若需鉴权填字符串；None=关闭鉴权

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

# question 可能是 list[str], list[dict], list[list[dict]], str分别处理
def completion_request(
    question: Union[str, list],
    use_chat: bool = False,
    model_id: str = MODEL_NAME,
    stop_tokens: Optional[str] = None,
    n_sampling: int=1,
    get_next_token_logits: int=1,
    next_token: list[str] = ["Yes", "No"],
    need_get_next_token: bool = False,
):
    client = OpenAI(
        api_key="EMPTY",
        base_url="http://127.0.0.1:8000/v1",
    )
    
    if isinstance(question,list):
        messages = question
        r = client.chat.completions.create(
            model=model_id, messages=messages,
            temperature=0.2, stop=["\n\n"]
        )
        return {"text":r.choices[0].message.content.strip()}
    elif isinstance(question,str):
        r = client.completions.create(
            model=model_id, prompt=question,
            temperature=0.2, stop=["\n\n"]
        )
        return {"text":r.choices[0].text.strip()}
# return 为一个dict比较好扩展 {"text":, "logits":}


if __name__ == "__main__":
    client_demo()