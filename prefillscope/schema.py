"""Fields and basic range checks shared by measured-run consumers."""

ROW_FIELDS = ("id", "ttft_ms", "latency_ms", "output_tokens", "queue_ms", "status")


def _valid(value):
    return type(value) in (int, float) and 0 <= value <= 2**53 - 1


def _text(value):
    return isinstance(value, str) and value.strip() and len(value) <= 1024


def check_run(r):
    if (r["engine"] not in ("numpy-full", "numpy-kv", "ollama", "sglang", "vllm", "llamacpp")
            or not _text(r["model"]) or not _text(r["workload"])
            or not _valid(r["elapsed_ms"]) or not r["elapsed_ms"]
            or (r["peak_gpu_mib"] is not None and not _valid(r["peak_gpu_mib"]))
            or any(type(r[k]) is not int or not 0 < r[k] < 2**53
                   for k in ("concurrency", "max_tokens"))):
        raise ValueError("invalid benchmark metadata")
    for row in r["rows"]:
        tokens = row["output_tokens"]
        first, last = row["ttft_ms"], row["latency_ms"]
        if (not _text(row["id"]) or row["status"] not in ("ok", "error")
                or not _valid(row["queue_ms"])
                or (tokens is not None and (type(tokens) is not int or not _valid(tokens)))
                or any(v is not None and not _valid(v) for v in (first, last))
                or (row["status"] == "ok" and (first is None or last is None or last < first))):
            raise ValueError("invalid benchmark row")
