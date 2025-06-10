from vllm.entrypoints.openai.api_server import OpenAIServer
from openai import OpenAI

MODEL_NAME: str           = "mistralai/Mistral-7B-Instruct-v0.2"  # HF 仓库名或本地路径
TENSOR_PARALLEL: int      = 2        # 用几张 GPU；1=单卡
HOST: str                 = "0.0.0.0"  # 监听地址（局域网可访问）
PORT: int                 = 8000     # HTTP 端口
MAX_BATCH_TOKENS: int     = 4096     # 每个批次 token 上限
GPU_MEM_UTIL: float | None = None    # 0–1，None 代表默认
API_KEY: str | None        = None    # 若需鉴权填字符串；None=关闭鉴权


def port():
    server = OpenAIServer(
        model=MODEL_NAME,
        tensor_parallel_size=TENSOR_PARALLEL,
        host=HOST,
        port=PORT,
        max_batch_tokens=MAX_BATCH_TOKENS,
        gpu_memory_utilization=GPU_MEM_UTIL,
        api_key=API_KEY,
    )
    print(
        f"[vLLM] Serving {MODEL_NAME!r} on http://{HOST}:{PORT} "
        f"(TP={TENSOR_PARALLEL}, max_batch_tokens={MAX_BATCH_TOKENS})"
    )
    server.serve()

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