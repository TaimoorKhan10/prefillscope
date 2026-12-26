"""Stream one request over IPv4 loopback. No API keys, redirects or proxies."""
import http.client
import json
import math
import socket
from threading import Timer
from time import perf_counter

_LINE_LIMIT = 64 * 1024
_BODY_LIMIT = 4 * 1024 * 1024


def _abort(sock):
    # A read timeout alone cannot stop a server trickling a byte at a time.
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _lines(response, end):
    remaining = _BODY_LIMIT
    while True:
        line = response.readline(_LINE_LIMIT + 1)
        if perf_counter() >= end:
            raise TimeoutError
        if not line:
            break
        remaining -= len(line)
        if remaining < 0 or len(line) > _LINE_LIMIT:
            raise ValueError
        yield line.decode("utf-8").rstrip("\r\n")


def _events(lines, native):
    """Handle Ollama NDJSON or SSE data fields, including multi-line events."""
    data = []
    for line in lines:
        if native:
            if line.strip():
                yield line
        elif not line:
            if data:
                yield "\n".join(data)
                data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        elif not line.startswith((":", "event:", "id:", "retry:")):
            raise ValueError
    # SSE requires a blank line to dispatch the final event.


def _parse(response, native, start, end):
    first = None
    count = None
    for event in _events(_lines(response, end), native):
        if not native and event.strip() == "[DONE]":
            break
        packet = json.loads(event)
        if not isinstance(packet, dict) or "error" in packet:
            raise ValueError
        if native:
            if type(packet.get("done")) is not bool:
                raise ValueError
            message = packet.get("message", {})
            if packet["done"]:
                count = packet.get("eval_count")
        else:
            choices = packet.get("choices")
            if not isinstance(choices, list) or len(choices) > 1:
                raise ValueError
            message = {}
            if choices:
                choice = choices[0]
                if not isinstance(choice, dict) or choice.get("finish_reason") == "error":
                    raise ValueError
                message = choice.get("delta", {})
            usage = packet.get("usage")
            if usage is not None:
                if not isinstance(usage, dict):
                    raise ValueError
                count = usage.get("completion_tokens")
        if not isinstance(message, dict):
            raise ValueError
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError
        if content and first is None:
            first = perf_counter()
        if native and packet["done"]:
            break
    else:
        raise ValueError  # EOF before a terminal event, even if content arrived.
    finish = perf_counter()
    if finish >= end:
        raise TimeoutError
    if first is None or (count is not None and (type(count) is not int or count < 0)):
        raise ValueError
    return {"ttft_ms": (first - start) * 1000, "latency_ms": (finish - start) * 1000,
            "output_tokens": count}


def stream(engine: str, port: int, model: str, prompt: str, max_tokens: int,
           timeout: float) -> dict:
    """Measure first visible content and completion, without retaining response text.

    Timeout is a wall-clock budget in seconds. Use a trusted local-only server.
    Counts are reported by the server and can include hidden reasoning tokens.
    """
    if (engine not in ("vllm", "sglang", "ollama", "llamacpp") or type(port) is not int
            or not 1 <= port <= 65535 or type(max_tokens) is not int
            or not 1 <= max_tokens <= 131072 or type(timeout) not in (int, float)
            or not 0 < timeout <= 3600 or not math.isfinite(timeout)):
        raise ValueError("invalid engine, port, token limit or timeout")
    if (not isinstance(model, str) or not model.strip() or len(model) > 512
            or not isinstance(prompt, str) or not 1 <= len(prompt) <= 1048576):
        raise ValueError("invalid model or prompt")
    native = engine == "ollama"
    if native and any(tag in model.lower() for tag in (":cloud", "-cloud")):
        raise ValueError("choose a local Ollama model")
    body = {"model": model, "stream": True,
            "messages": [{"role": "user", "content": prompt}]}
    if native:
        path = "/api/chat"
        body["options"] = {"temperature": 0, "num_predict": max_tokens}
    else:
        path = "/v1/chat/completions"
        body.update(max_tokens=max_tokens, temperature=0, stream_options={"include_usage": True})
    payload = json.dumps(body).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    start = perf_counter()
    end = start + timeout
    timer = None
    try:
        conn.connect()
        timer = Timer(max(0, end - perf_counter()), _abort, args=(conn.sock,))
        timer.daemon = True
        timer.start()
        conn.request("POST", path, payload, {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError
            return _parse(response, native, start, end)
    except (OSError, http.client.HTTPException, ValueError, RecursionError, OverflowError) as exc:
        # Never echo raw HTTP exceptions, payloads, URLs, prompts or server messages.
        if isinstance(exc, TimeoutError) or perf_counter() >= end:
            raise ValueError("local inference timed out") from None
        raise ValueError("local inference failed or stream was incomplete") from None
    finally:
        if timer is not None:
            timer.cancel()
        conn.close()
