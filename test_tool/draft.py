# file: test_vllm_stream.py
import asyncio
import sys
import time

MODEL_PATH = "/home/lijiakun25/models/Qwen3-8b"
PROMPT = "用一句话介绍你自己，并继续输出几句。"

def test_llm_generate_stream():
    """
    尝试：llm.generate(..., stream=True)
    如果当前 vLLM 版本支持，会逐步打印增量文本；
    如果不支持，要么抛 TypeError，要么只返回一次性完整文本。
    """
    print("\n[TEST 1] LLM.generate(stream=True) ...")
    try:
        from vllm import LLM, SamplingParams
    except Exception as e:
        print(f"[TEST 1] vLLM import failed: {e}")
        return False

    try:
        llm = LLM(model=MODEL_PATH, tensor_parallel_size=2,trust_remote_code=True, dtype="half")
        sp = SamplingParams(temperature=0.6, max_tokens=128)

        started = time.time()
        # 关键：尝试 stream=True
        stream_iter = llm.generate(PROMPT, sampling_params=sp, stream=True)
        last_len = 0
        got_any_delta = False

        for step in stream_iter:
            # vLLM 大多数版本 step.outputs[0].text 是“当前累计文本”
            cur_text = step.outputs[0].text if step.outputs and step.outputs[0] else ""
            if len(cur_text) > last_len:
                delta = cur_text[last_len:]
                last_len = len(cur_text)
                if delta:
                    got_any_delta = True
                    # 增量打印
                    sys.stdout.write(delta)
                    sys.stdout.flush()

        print("\n[TEST 1] done in %.2fs" % (time.time() - started))
        if got_any_delta:
            print("[TEST 1] ✅ 看起来 `LLM.generate(..., stream=True)` 在此版本下是流式可用的。")
            return True
        else:
            print("[TEST 1] ⚠️ 没有检测到增量（可能是一次性返回或该版本不支持真正的流式）。")
            return False

    except TypeError as e:
        # 常见：不支持 stream 参数
        print(f"[TEST 1] ❌ TypeError（可能此版本不支持 stream 参数）：{e}")
        return False
    except Exception as e:
        print(f"[TEST 1] ❌ 其他异常：{e}")
        return False


async def test_async_engine_stream():
    """
    使用 AsyncLLMEngine 做真正的流式增量（官方推荐的离线流式方式）。
    各版本 API 名称可能略有差异，这里做了兼容尝试：
    - 优先使用 examples 常见写法：AsyncLLMEngine + engine.generate(..., stream=True)
    - 若需要 RequestOutputKind.DELTA/部分字段变动，请根据你本地 vLLM 版本微调
    """
    print("\n[TEST 2] AsyncLLMEngine streaming ...")
    try:
        # 新版本路径
        from vllm.engine.async_llm_engine import AsyncLLMEngine, AsyncEngineArgs
        engine_args = AsyncEngineArgs(
            model=MODEL_PATH,
            tensor_parallel_size=2,
            trust_remote_code=True,
            dtype="half",
        )
        engine = AsyncLLMEngine.from_engine_args(engine_args)

        started = time.time()
        request_id = "stream-test-1"

        # 大多数版本提供 stream=True 的异步生成；
        # 某些版本需要指定 output_kind=...，或者 await engine.add_request(...) 后 async for engine.get_request_output(...)
        # 这里优先尝试较新/常见的接口：
        try:
            # 方式 A：直接 generate
            agen = engine.generate(
                prompt=PROMPT,
                sampling_params={"temperature": 0.6, "max_tokens": 128},
                request_id=request_id,
                stream=True,
            )
            got_any = False
            async for out in agen:
                # 有的版本 out.text_delta / out.outputs[0].text_delta；有的用累计文本
                delta = None
                # 尝试多种字段名以适配不同版本：
                for cand in ("text_delta",):
                    if hasattr(out, cand) and getattr(out, cand):
                        delta = getattr(out, cand)
                        break
                if delta is None:
                    # 回退到累计文本
                    if getattr(out, "outputs", None) and out.outputs and hasattr(out.outputs[0], "text"):
                        delta = out.outputs[0].text  # 可能是累计；即使是累计也能看到在不断变长
                if delta:
                    got_any = True
                    sys.stdout.write(delta)
                    sys.stdout.flush()

            print("\n[TEST 2] done in %.2fs" % (time.time() - started))
            if got_any:
                print("[TEST 2] ✅ AsyncLLMEngine 流式可用。")
                return True
            else:
                print("[TEST 2] ⚠️ 没拿到增量，请根据你本地 vLLM 版本调整字段（text_delta / outputs[0].text 等）。")
                return False

        except TypeError:
            # 方式 B：老版本需要 add_request/get_request_output
            print("[TEST 2] Fallback to add_request/get_request_output API...")
            request_id = await engine.add_request(
                prompt=PROMPT,
                sampling_params={"temperature": 0.6, "max_tokens": 128},
            )
            got_any = False
            while True:
                out = await engine.get_request_output(request_id)
                if out is None:
                    await asyncio.sleep(0.01)
                    continue
                if out.finished:
                    break
                # 同样尝试 text_delta / 累计文本
                delta = getattr(out, "text_delta", None)
                if delta is None and getattr(out, "outputs", None) and out.outputs and hasattr(out.outputs[0], "text"):
                    delta = out.outputs[0].text
                if delta:
                    got_any = True
                    sys.stdout.write(delta)
                    sys.stdout.flush()

            print("\n[TEST 2] done in %.2fs" % (time.time() - started))
            if got_any:
                print("[TEST 2] ✅ AsyncLLMEngine 流式可用（老接口）。")
                return True
            else:
                print("[TEST 2] ⚠️ 仍未检测到增量，请确认本地 vLLM 版本的 API。")
                return False

    except Exception as e:
        print(f"[TEST 2] ❌ 异常：{e}")
        return False


def main():
    ok1 = test_llm_generate_stream()
    try:
        ok2 = asyncio.run(test_async_engine_stream())
    except RuntimeError:
        # 某些环境已有事件循环
        loop = asyncio.get_event_loop()
        ok2 = loop.run_until_complete(test_async_engine_stream())
    print("\n=== SUMMARY ===")
    print(f"LLM.generate(stream=True) supported? {'YES' if ok1 else 'NO/UNCLEAR'}")
    print(f"AsyncLLMEngine streaming supported? {'YES' if ok2 else 'NO'}")


if __name__ == "__main__":
    main()
