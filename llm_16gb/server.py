"""OpenAI-compatible API server for Qwen3.5-35B-A3B."""

import argparse
import asyncio
import json
import queue
import re
import threading
import time
import uuid
from pathlib import Path

import mlx.core as mx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .cache import HybridCache
from .cli import load_non_expert_weights
from .config import ModelConfig
from .expert_store import ExpertStore
from .generate import sample_token
from .model.qwen35 import Qwen35MoE
from .tokenizer import ChatTokenizer

MODEL_NAME = "qwen3.5-35b-a3b"

app = FastAPI(title="llm-16gb")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state set by main()
model: Qwen35MoE | None = None
tokenizer: ChatTokenizer | None = None
config: ModelConfig | None = None
expert_store: ExpertStore | None = None
# Threading lock — serializes model access without blocking the event loop
_model_lock = threading.Lock()

# Regex for parsing Qwen3.5 tool call blocks
_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>]+)>\s*(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_PARAM_RE = re.compile(
    r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)

_SENTINEL = object()


def _generate_blocking(
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    stop: list[str] | None,
    tools: list[dict] | None,
    token_queue: queue.Queue | None = None,
) -> str:
    """Run generation synchronously. Optionally puts tokens into a queue for streaming.

    Returns the full raw text.
    """
    try:
        with _model_lock:
            token_ids = tokenizer.apply_chat(messages, tools=tools)
            cache = HybridCache(config)

            print(f"  [gen] prompt: {len(token_ids)} tokens, max_tokens: {max_tokens}")
            t0 = time.time()

            # Process prompt
            for tid in token_ids:
                logits = model(mx.array([[tid]], dtype=mx.int32), cache)
                cache.advance(1)
                mx.eval(logits)

            prompt_time = time.time() - t0
            print(f"  [gen] prompt done in {prompt_time:.1f}s ({len(token_ids)/prompt_time:.1f} tok/s)")

            full_text = []
            t_gen = time.time()

            for step in range(max_tokens):
                next_logits = logits[0, -1, :]
                next_id = sample_token(next_logits, temperature, top_p, top_k)

                if next_id == tokenizer.eos_token_id:
                    if token_queue:
                        token_queue.put(("", "stop"))
                    break

                token_str = tokenizer.decode([next_id])

                # Check stop sequences
                stopped = False
                if stop:
                    for s in stop:
                        if s in token_str:
                            token_str = token_str.split(s)[0]
                            if token_str:
                                full_text.append(token_str)
                            if token_queue:
                                token_queue.put((token_str, "stop"))
                            stopped = True
                            break

                if stopped:
                    break

                full_text.append(token_str)
                if token_queue:
                    token_queue.put((token_str, None))

                logits = model(mx.array([[next_id]], dtype=mx.int32), cache)
                cache.advance(1)
                mx.eval(logits)
            else:
                # Hit max_tokens
                if token_queue:
                    token_queue.put(("", "length"))

            gen_time = time.time() - t_gen
            n = len(full_text)
            print(f"  [gen] generated {n} tokens in {gen_time:.1f}s ({n/gen_time:.2f} tok/s)" if n else "  [gen] no tokens generated")

            if token_queue:
                token_queue.put(_SENTINEL)
    except Exception as e:
        print(f"  [gen] ERROR: {e}")
        import traceback
        traceback.print_exc()
        if token_queue:
            token_queue.put(("", "stop"))
            token_queue.put(_SENTINEL)
        raise

        # Log cache stats
        stats = expert_store.cache_stats
        print(f"  [cache] {stats['cached']}/{stats['capacity']} slots, "
              f"hit rate: {stats['hit_rate']:.1%} ({stats['hits']}/{stats['hits']+stats['misses']})")

        return "".join(full_text)


def _make_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:12]}"


def _parse_tool_calls(text: str) -> list[dict] | None:
    """Parse Qwen3.5 <tool_call> blocks into OpenAI-format tool_calls."""
    matches = _TOOL_CALL_RE.findall(text)
    if not matches:
        return None

    tool_calls = []
    for func_name, params_block in matches:
        params = {}
        for param_name, param_value in _PARAM_RE.findall(params_block):
            val = param_value.strip()
            try:
                val = json.loads(val)
            except (json.JSONDecodeError, ValueError):
                pass
            params[param_name] = val

        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "type": "function",
            "function": {
                "name": func_name.strip(),
                "arguments": json.dumps(params),
            },
        })

    return tool_calls


def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> wrapper if present."""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text


def _split_content_and_tool_calls(raw_text: str) -> tuple[str, list[dict] | None]:
    """Split raw model output into content text and parsed tool calls."""
    text = _strip_think_tags(raw_text)
    tool_calls = _parse_tool_calls(text)

    if tool_calls:
        content = text.split("<tool_call>")[0].strip()
    else:
        content = text

    return content, tool_calls


@app.get("/v1/cache/stats")
async def cache_stats():
    return expert_store.cache_stats


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": 0,
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()

    messages = body.get("messages", [])
    stream = body.get("stream", False)
    max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or 512
    temperature = body.get("temperature", 0.7)
    top_p = body.get("top_p", 0.9)
    top_k = body.get("top_k", 40)
    stop = body.get("stop")
    tools = body.get("tools")
    if isinstance(stop, str):
        stop = [stop]

    chat_id = _make_id()
    created = int(time.time())

    print(f"\n[request] {chat_id} | stream={stream} | msgs={len(messages)} | max_tokens={max_tokens} | temp={temperature}")

    if stream:
        return StreamingResponse(
            _stream_response(chat_id, created, messages, max_tokens, temperature, top_p, top_k, stop, tools),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming: run in thread to avoid blocking event loop
    loop = asyncio.get_event_loop()
    raw_text = await loop.run_in_executor(
        None, _generate_blocking, messages, max_tokens, temperature, top_p, top_k, stop, tools, None,
    )

    content, tool_calls = _split_content_and_tool_calls(raw_text)
    finish = "stop"

    message = {"role": "assistant", "content": content or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish = "tool_calls"

    return JSONResponse({
        "id": chat_id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL_NAME,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": len(tokenizer.encode(raw_text)) if raw_text else 0,
            "total_tokens": 0,
        },
    })


def _make_chunk(chat_id, created, delta, finish_reason=None):
    return {
        "id": chat_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": MODEL_NAME,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


async def _stream_response(chat_id, created, messages, max_tokens, temperature, top_p, top_k, stop, tools):
    """SSE generator for streaming responses.

    Thinking tokens are streamed as reasoning_content in the delta
    (compatible with DeepSeek/OpenAI reasoning format).
    """
    print(f"  [stream] starting generation for {chat_id}")
    # Emit role chunk immediately
    yield f"data: {json.dumps(_make_chunk(chat_id, created, {'role': 'assistant', 'content': ''}))}\n\n"

    # Always use queue-based streaming so the connection stays alive
    q = queue.Queue()
    loop = asyncio.get_running_loop()
    gen_future = loop.run_in_executor(
        None, _generate_blocking, messages, max_tokens, temperature, top_p, top_k, stop, tools, q,
    )

    thinking = True
    all_tokens = []
    finish = "stop"

    while True:
        item = await loop.run_in_executor(None, q.get)
        if item is _SENTINEL:
            break

        token_str, reason = item

        if token_str:
            all_tokens.append(token_str)

            if thinking:
                # Check if we've hit </think> yet
                joined = "".join(all_tokens)
                if "</think>" in joined:
                    # Find the token that completed </think>
                    thinking = False
                    after = joined.split("</think>", 1)[1]
                    if after.strip():
                        yield f"data: {json.dumps(_make_chunk(chat_id, created, {'content': after}))}\n\n"
                else:
                    # Stream as reasoning_content for thinking preview
                    yield f"data: {json.dumps(_make_chunk(chat_id, created, {'reasoning_content': token_str}))}\n\n"
            else:
                yield f"data: {json.dumps(_make_chunk(chat_id, created, {'content': token_str}))}\n\n"

        if reason:
            finish = reason

    # Check for tool calls in the full output
    if tools:
        raw_text = "".join(all_tokens)
        content, tool_calls = _split_content_and_tool_calls(raw_text)
        if tool_calls:
            for i, tc in enumerate(tool_calls):
                delta = {"tool_calls": [{"index": i, "id": tc["id"], "type": "function", "function": tc["function"]}]}
                yield f"data: {json.dumps(_make_chunk(chat_id, created, delta))}\n\n"
            yield f"data: {json.dumps(_make_chunk(chat_id, created, {}, 'tool_calls'))}\n\n"
            yield "data: [DONE]\n\n"
            return

    # Check if generation thread raised an exception
    if gen_future.done() and gen_future.exception():
        print(f"  [stream] generation error: {gen_future.exception()}")

    print(f"  [stream] done for {chat_id}")
    yield f"data: {json.dumps(_make_chunk(chat_id, created, {}, finish))}\n\n"
    yield "data: [DONE]\n\n"


def main():
    parser = argparse.ArgumentParser(description="OpenAI-compatible API server for Qwen3.5-35B-A3B")
    parser.add_argument("--model-dir", type=str, default="/Volumes/SanDisk/ai-models/qwen35-a3b")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cache-size", type=int, default=256,
                        help="Number of experts to cache in RAM (each ~1.7MB)")
    args = parser.parse_args()

    global model, tokenizer, config, expert_store

    model_dir = Path(args.model_dir)
    config = ModelConfig.from_hf_config(model_dir / "config.json")
    config.expert_store_path = str(model_dir / "experts")
    config.non_expert_weights_path = str(model_dir / "non_expert_weights.safetensors")

    print("Qwen3.5-35B-A3B | OpenAI-compatible API server")
    print(f"  Expert store: {config.expert_store_path}")

    expert_store = ExpertStore(config, config.expert_store_path, cache_size=args.cache_size)
    model = Qwen35MoE(config, expert_store)
    load_non_expert_weights(model, Path(config.non_expert_weights_path))
    tokenizer = ChatTokenizer(model_dir)

    import uvicorn
    print(f"\nServer ready at http://{args.host}:{args.port}")
    print(f"  POST http://{args.host}:{args.port}/v1/chat/completions")
    print(f"  GET  http://{args.host}:{args.port}/v1/models")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
