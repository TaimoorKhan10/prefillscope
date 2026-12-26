"""Bounded local inference experiments. Reports exclude prompts and completions."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
from threading import Event, Thread
from time import perf_counter

from .stream import stream

PORTS = {"llamacpp": 8080, "ollama": 11434, "sglang": 30000, "vllm": 8000}
CPU = ("numpy-full", "numpy-kv")


def synthetic(i):
    return ("Explain the data structure in one short paragraph. " +
            ("stack", "queue", "heap", "trie")[i % 4] + f" Example {i}.")


def cpu_runner(engine, limit):
    from .oracle import TinyDecoder
    model = TinyDecoder()

    def run(prompt):
        # Fixed byte mapping for compute tests only. No language quality claims.
        tokens = [c % model.vocab for c in prompt.encode()]
        if len(tokens) > 512:
            raise ValueError("CPU prompt exceeds 512 bytes")
        cache = ()
        start = perf_counter()
        for step in range(limit):
            if engine == "numpy-kv":
                logits, cache = model.forward(tokens if not step else tokens[-1:], cache)
            else:
                logits, _ = model.forward(tokens)
            tokens.append(int(logits[-1].argmax()))
            if not step:
                first = perf_counter()
        return dict(ttft_ms=(first - start) * 1000,
                    latency_ms=(perf_counter() - start) * 1000, output_tokens=limit)
    return run


def gpu_usage():
    # Do not search the checkout or PATH for an executable.
    exe = Path("/usr/bin/nvidia-smi")
    if not exe.is_file():
        return None
    try:
        data = subprocess.check_output([str(exe), "--query-gpu=memory.used",
                                        "--format=csv,noheader,nounits"],
                                       stderr=subprocess.DEVNULL, timeout=2, text=True)
        values = [int(v) for v in data.splitlines()]
        return sum(values) if values and min(values) >= 0 else None
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


@contextmanager
def sample_gpu(enabled):
    samples = []
    stop = Event()

    def collect():
        while not stop.is_set():
            value = gpu_usage()
            if value is None:
                break
            samples.append(value)
            stop.wait(.2)

    worker = Thread(target=collect, daemon=True)
    if enabled:
        worker.start()
    try:
        yield samples
    finally:
        stop.set()
        if enabled:
            worker.join()


def prompt_set(path, count):
    if path is None:
        return [synthetic(i) for i in range(count)]
    with path.open("rb") as f:
        raw = f.read(4_194_305)
    if len(raw) > 4_194_304:
        raise ValueError("input exceeds 4 MiB")
    prompts = []
    for line in raw.splitlines():
        r = json.loads(line)
        if (not isinstance(r, dict) or set(r) != {"prompt"} or
                not isinstance(r["prompt"], str) or not 1 <= len(r["prompt"]) <= 65536):
            raise ValueError("each line must contain a nonempty prompt (max 65536 characters)")
        prompts.append(r["prompt"])
    if not 1 <= len(prompts) <= 1000:
        raise ValueError("use 1–1000 prompts")
    return prompts


def benchmark(args):
    cpu = args.engine in CPU
    if not (1 <= args.requests <= 1000 and 1 <= args.concurrency <= 32 and
            1 <= args.max_tokens <= (128 if cpu else 4096) and
            0 <= args.warmup <= 10 and 0 < args.timeout <= 600):
        raise ValueError("invalid workload, concurrency, warmup, token limit or timeout")
    if args.prompts and args.requests != 12:
        raise ValueError("custom prompts determine the request count")
    prompts = prompt_set(args.prompts, args.requests)
    fingerprint = sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()
    if cpu:
        if args.port is not None or args.model or args.gpu:
            raise ValueError("CPU reference uses a fixed model and no GPU or port")
        model = "TinyDecoder-seed7"
        if any(len(p.encode()) > 512 for p in prompts):
            raise ValueError("CPU prompts must fit in 512 bytes")
        runner = cpu_runner(args.engine, args.max_tokens)
    else:
        model = args.model
        if not model or not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,160}", model):
            raise ValueError("supply a local --model identifier")
        port = args.port if args.port is not None else PORTS[args.engine]
        if not 1 <= port <= 65535:
            raise ValueError("invalid local port")

        def runner(prompt):
            return stream(args.engine, port, model, prompt, args.max_tokens, args.timeout)

    for i in range(args.warmup):
        runner(prompts[i % len(prompts)])

    def task(i):
        queue = (perf_counter() - start) * 1000
        try:
            data = runner(prompts[i])
            return dict(id=f"r{i:04}", status="ok", queue_ms=queue, **data)
        except ValueError:
            return dict(id=f"r{i:04}", status="error", queue_ms=queue, ttft_ms=None,
                        latency_ms=None, output_tokens=None)

    with sample_gpu(args.gpu) as readings, ThreadPoolExecutor(args.concurrency) as pool:
        start = perf_counter()
        rows = list(pool.map(task, range(len(prompts))))
        elapsed = (perf_counter() - start) * 1000
    times = sorted(r["ttft_ms"] for r in rows if r["status"] == "ok")
    complete = len(times) == len(rows)
    tokens = [r["output_tokens"] for r in rows]
    tps = None if None in tokens else sum(tokens) * 1000 / elapsed
    return dict(schema=1, engine=args.engine, model=model, concurrency=args.concurrency,
                workload=fingerprint, warmup=args.warmup, max_tokens=args.max_tokens,
                elapsed_ms=elapsed, peak_gpu_mib=max(readings, default=None),
                gpu_samples=len(readings), output_tps=tps, errors=len(rows) - len(times),
                p95_ttft_ms=times[math.ceil(.95 * len(rows)) - 1] if complete else None,
                python=platform.python_version(), architecture=platform.machine(), rows=rows)


def write_private(path, body):
    with open(path, "x", encoding="utf8", opener=lambda p, f: os.open(p, f, 0o600)) as f:
        f.write(body)


def configure(sub):
    p = sub.add_parser("bench", help="measure local streaming or CPU inference")
    p.add_argument("--engine", choices=(*CPU, *PORTS), required=True)
    p.add_argument("--model")
    p.add_argument("--port", type=int)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--requests", type=int, default=12)
    group.add_argument("--prompts", type=Path)
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--timeout", type=float, default=60, help="server deadline per request (seconds)")
    p.add_argument("--gpu", action="store_true", help="sample Linux device memory via nvidia-smi")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("explore", help="compare benchmark files in an offline HTML report")
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--html", type=Path, required=True)
    p = sub.add_parser("gate", help="check paired benchmark files")
    p.add_argument("runs", nargs=2, type=Path)
    p.add_argument("--max-extra-ms", type=float, required=True)
    p.add_argument("--include-queue", action="store_true", help="start timing at burst arrival")


def read_run(path):
    with path.open("rb") as f:
        data = f.read(8 * 1024**2 + 1)
    if len(data) > 8 * 1024**2:
        raise ValueError("benchmark exceeds 8 MiB")
    return json.loads(data)


def execute(args):
    from .explorer import render
    from .measure import measured
    if args.mode == "bench":
        if args.out.exists() or args.out.is_symlink():
            raise ValueError("choose a new output file")
        result = benchmark(args)
        write_private(args.out, json.dumps(result, allow_nan=False, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in ("engine", "errors", "elapsed_ms",
                                                "output_tps", "p95_ttft_ms", "peak_gpu_mib")}))
        return int(result["errors"] > 0)
    runs = [read_run(p) for p in args.runs]
    report = render(runs)
    if args.mode == "explore":
        write_private(args.html, report)
        return 0
    if not math.isfinite(args.max_extra_ms) or args.max_extra_ms < 0:
        raise ValueError("use a finite nonnegative threshold")
    a, b = runs
    if any(a.get(k) != b.get(k) for k in ("concurrency", "warmup")):
        raise ValueError("compare runs with the same concurrency and warmup")

    def scores(run):
        return {r["id"]: (r["ttft_ms"] + (r["queue_ms"] if args.include_queue else 0)
                          if r["status"] == "ok" else None) for r in run["rows"]}

    result = measured(scores(a), scores(b), args.max_extra_ms)
    result["include_client_queue"] = args.include_queue
    print(json.dumps(result, indent=2))
    return int(not result["passed"])
