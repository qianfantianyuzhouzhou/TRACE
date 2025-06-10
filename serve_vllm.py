from vllm.entrypoints.openai.api_server import run_server
from openai import OpenAI
import asyncio
from argparse import PARSER

MODEL_NAME: str           = "/home/lijiakun25/models/Qwen2.5-3b-Instruct"  # HF 仓库名或本地路径
TENSOR_PARALLEL: int      = 2        # 用几张 GPU；1=单卡
HOST: str                 = "0.0.0.0"  # 监听地址（局域网可访问）
PORT: int                 = 8000     # HTTP 端口
MAX_BATCH_TOKENS: int     = 4096     # 每个批次 token 上限
GPU_MEM_UTIL: float | None = None    # 0–1，None 代表默认
API_KEY: str | None        = None    # 若需鉴权填字符串；None=关闭鉴权


def make_argv() -> list[str]:
    """把上面的常量转成 CLI 形参列表，供 parser 使用"""
    argv = [
        "--model", MODEL_NAME,
        "--tensor-parallel-size", str(TENSOR_PARALLEL),
        "--host", HOST,
        "--port", str(PORT),
        "--max-batch-tokens", str(MAX_BATCH_TOKENS),
        "--trust-remote-code",              # Qwen 系列必须
    ]
    if GPU_MEM_UTIL is not None:
        argv += ["--gpu-memory-utilization", str(GPU_MEM_UTIL)]
    if API_KEY:
        argv += ["--api-key", API_KEY]
    return argv

def port():
    parser = PARSER()
    args = parser.parse_args(make_argv())
    # run_server 是 async 函数，需要 asyncio 驱动
    asyncio.run(run_server(args))

def client_demo():
    client = OpenAI(
        api_key=None,
        base_url="http://127.0.0.1:8000/v1",
    )

    messages = [
        {"role": "system", "content": "你是一位中文助手。"},
        {"role": "user",   "content": "用一句话解释 continuous batching 的原理"},
    ]
    resp = client.chat.completions.create(
        model="mistralai/Mistral-7B-Instruct-v0.2",
        messages=messages,
        temperature=0.2,
        stream=False,        # TRUE 可改成流式返回
    )

    print(resp.choices[0].message.content)

if __name__ == "__main__":
    port()
    client_demo()