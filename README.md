# PrefillScope

Choose a measured concurrency level under a latency budget. Catch individual requests that get slower after a serving change.

**[Explore measured Ollama and llama.cpp runs](https://prefillscope.publicmug1.chatgpt.site/)** · [Run your own benchmark](BENCHMARKS.md) · [Use the CI gate](action.yml)

The live example uses one tiny, untrained model on two CPU servers. Toggle **Include client queue time** to see how waiting for a worker changes latency. You can also load two benchmark files locally.

## Which concurrency meets the budget?

Run this from a checkout with Python 3.10+. The [nine CPU trials](benchmarks/burst/) are included.

```sh
python -m prefillscope optimize benchmarks/burst/*.json --max-p95-ms 200 --html decision.html
```

Open `decision.html` to inspect each trial. On this tiny untrained CPU decoder, only one client met the 200 ms burst p95 budget in all three repeats. Lower the budget to 100 ms and the optimizer declines to recommend any tested setting.

[Measure your own server](OPTIMIZE.md) · [Selection method and limits](OPTIMIZE.md#decision-rule)

## When p95 misses a regression

In the built-in simulation, 40 later requests jump ahead of one uncached search. Time to first token (TTFT) improves at p95, yet that search waits **134.78 ms longer**. PrefillScope finds the request, reduces the workload to a failing test and compares an alternative scheduling rule.

![Simulated first-token latency across three policies](examples/burst.svg)

## Measure real inference

[Benchmark guide](BENCHMARKS.md) · [Raw CPU results](benchmarks/) · [Security and data handling](SECURITY.md)

Compare local vLLM, SGLang, llama.cpp or Ollama streams and fail CI on slow or missing responses. Try the measured CPU example offline with the standard library. The two runs use the same tiny random-weight transformer with and without KV reuse.

```sh
python -m prefillscope explore benchmarks/numpy-full.json benchmarks/numpy-kv.json --html cpu.html
```

## Reproduce the scheduling simulation offline

Python 3.10+ is enough. No API keys, model weights or GPU.

```sh
git clone https://github.com/TaimoorKhan10/prefillscope.git
cd prefillscope
python -m prefillscope demo --html report.html
```

Open `report.html`. The timeline starts on `cold-search`. Select **fair** to see when the same request would start with a 20 ms aging threshold. Select any other request to inspect the tradeoff. Reports are self-contained and include IDs and timing metadata, omitting token arrays.

## Turn a regression into a test

```sh
python -m prefillscope demo --max-extra-ms 20 --shrink repro.jsonl
python -m prefillscope run repro.jsonl --max-extra-ms 20
python -m prefillscope demo --policy fair --max-extra-ms 20
```

The first two commands intentionally exit 1. The last exits 0. The gate compares each request's TTFT against FIFO. The demo shrinks from 43 to 9 requests, preserving a 20.20 ms regression for the same ID. Removing any single remaining request other than the victim breaks that witness. Reduction tries chunks then single deletions, stopping at 250 trials. A capped result may shrink further. Replay with the same model settings. Use fresh output filenames.

## Check results from your own server

```sh
python -m prefillscope measure examples/base.jsonl examples/next.jsonl --max-extra-ms 20
```

The example files are synthetic. Replace them with paired benchmark exports, one JSON object per line, such as `{"id":"search","ttft_ms":18.4}`. Use stable, unique IDs and the same requests on both systems. A missing candidate ID, a null time (timeout), or an increase above the threshold fails the check. Incomplete candidates have no p95. Unknown IDs or an incomplete baseline are input errors. Exit codes are 0 for pass, 1 for regression and 2 for invalid input.

Measurement mode uses supplied times directly. It does not infer the cause of a slowdown. Repeat noisy benchmarks before drawing conclusions.

## Simulate your own workload

Pass JSONL to `python -m prefillscope run trace.jsonl --html run.html --json metrics.json`. Each line must contain exactly these fields.

```json
{"id":"request-1","arrival_ms":0,"tokens":[10,20,30,40,50],"output":12}
```

Use synthetic or approved data. Token IDs can reveal text. Reduced traces include the original tokens. Treat them as sensitive. Arrival times are relative to the start of the workload. Input order breaks ties.

- **fifo** admits the oldest request first. **prefix** prefers the longest reusable prefix. **fair** switches to FIFO when the oldest wait reaches `--age-ms`. All three reuse cached blocks. Aging changes priority and cannot guarantee a latency bound.
- Each step gives active decoders one token, then spends the remaining token budget on prefill in admission order. Finishing prefill emits the first token. The clock advances by step overhead plus the number of prefill and decode tokens times their respective costs.
- Admission reserves capacity for prompt and output growth. If the selected request cannot fit, admission pauses until capacity frees up. Full prompt blocks become reusable on completion. Idle leaves are evicted least recently used first. Active prefixes are pinned. The final prompt token is always recomputed to produce logits.
- The simulator drains a finite trace. Overtakes count strictly later arrivals that start earlier. Percentiles use nearest rank. Output throughput includes idle time from first arrival to final completion.

These are deterministic experiments with illustrative costs. They omit GPU parallelism, network overhead, preemption and kernel behavior. They do not estimate production throughput or reproduce a particular serving engine. Start with small traces. Prefix ranking scans the waiting queue.

## Check numerical correctness separately

```sh
python -m pip install '.[verify]'
python -m prefillscope verify
python -m unittest -v
```

An optional NumPy decoder with random weights, rotary embeddings and causal attention compares full forward passes with cached, branched and token-by-token evaluation. A mismatched prefix serves as a negative control. This tests mathematical reuse in a tiny reference model independently of the scheduling simulation. Installing the package also exposes the `prefillscope` command.

Related work and motivation include [vLLM's block cache design](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md) and [SGLang's discussion of uncached requests](https://github.com/sgl-project/sglang/issues/31954). The synthetic example makes no claims about either project's current performance.
