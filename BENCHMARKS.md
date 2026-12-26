# Measure a deployment before switching traffic

Use an isolated Python 3.10+ environment. From the checkout, `python -m pip install .` installs the CLI. Server measurements and comparisons use only the Python standard library.

## Capture

Start a **trusted local** server with a model already on disk. For Ollama set `OLLAMA_NO_CLOUD=1` on the server. Choose the command matching your runtime and substitute the actual served name for MODEL. PrefillScope never installs a model.

```sh
prefillscope bench --engine vllm --model MODEL --port 8000 --out baseline.json
prefillscope bench --engine sglang --model MODEL --port 30000 --out candidate.json
prefillscope bench --engine ollama --model MODEL --port 11434 --out ollama.json
prefillscope bench --engine llamacpp --model MODEL --port 8080 --out llama.json
```

vLLM, SGLang and llama.cpp use streaming OpenAI-compatible chat with usage enabled. Ollama uses native streaming chat. Use equivalent weights, chat templates, sampling and hardware for meaningful comparisons. Use non-reasoning models that emit visible text within the output budget. Endpoint compatibility varies by server version.

Defaults are one warmup, 12 synthetic prompts, 16 output tokens, one concurrent client and a 60 second deadline per server call. Adjust with `--warmup`, `--requests`, `--max-tokens`, `--concurrency` and `--timeout`. Alternatively use `--prompts tasks.jsonl` containing one object like `{"prompt":"Describe a queue."}` per line, up to 1,000 prompts or 4 MiB. Warmups reuse prompts from the start and may warm caches. A failed warmup aborts before measurement. Use zero warmups to record cold starts.

## Compare or fail CI

```sh
prefillscope explore baseline.json candidate.json --html compare.html
prefillscope gate baseline.json candidate.json --max-extra-ms 25
```

Open compare.html locally. Inspect each request and swap the baseline. The chart pairs requests by position-derived ID after verifying the prompt fingerprint and token limit. The gate also requires matching concurrency and warmup count. A missing, failed or over-budget candidate request fails the gate (exit 1). An incomplete baseline or invalid input exits 2. Choose a threshold using repeated control runs on comparable hardware. A single outlier warrants investigation, not an automatic diagnosis.

For GitHub Actions, check out the repository containing both run files. Use read-only contents permissions, a Linux runner and Python 3.10+. For reproducible deployment, pin the action to a reviewed commit SHA.

```yaml
- uses: TaimoorKhan10/prefillscope@v0.2.0
  with:
    baseline: baseline.json
    candidate: candidate.json
    max-extra-ms: '25'
```

## Reading the numbers

- TTFT starts at the client connection attempt and stops on the first nonempty content fragment. It ignores role announcements and hidden reasoning. Total latency ends at the terminal stream event. Neither includes waiting for a client thread.
- The load generator submits a burst to a bounded pool. `queue_ms` is dispatch delay from burst start, **not server queue time**. Large client waits can result from low concurrency. Use the simulator to examine scheduling hypotheses and server telemetry to check causes.
- Throughput divides reported output tokens by whole-burst wall time. Server counts may include hidden tokens. Missing counts suppress throughput. A failed stream suppresses p95. Errors retain their request IDs.
- On Linux, `--gpu` samples device-wide memory from /usr/bin/nvidia-smi roughly every 200 ms, summing visible GPUs. It includes other processes and can miss short peaks. No readings means null. It does not estimate KV memory.

## Reproduce the checked-in CPU sample

```sh
python -m pip install '.[verify]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m prefillscope bench --engine numpy-full --requests 32 --max-tokens 32 --warmup 3 --out full.json
python -m prefillscope bench --engine numpy-kv --requests 32 --max-tokens 32 --warmup 3 --out kv.json
python -m prefillscope explore full.json kv.json --html cpu.html
```

[Full recomputation](benchmarks/numpy-full.json) and [KV reuse](benchmarks/numpy-kv.json) are single sequential runs on a shared AMD EPYC 9V74 CPU. The two-layer NumPy decoder uses random weights, seed 7 and a byte-to-ID mapping. Both compute the full prompt for the first token. Only later tokens benefit from reuse. The results measure execution of this tiny model, with no language quality or GPU performance implications.

The [server workflow](.github/workflows/ollama.yml) uses a different random one-layer GGUF fixture with a constrained output head. It downloads checksum-pinned official binaries, serves the same generated file sequentially on loopback, and uploads raw JSON and an interactive report for seven days. This tests real inference and transport. Engine defaults, cache behavior and runner noise can differ. Do not rank production deployments by this fixture.
