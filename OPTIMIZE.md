# Choose a measured serving configuration

Start with a question you can test. For a burst of 32 requests, which client concurrency delivers the most output tokens per second while keeping p95 time to first visible content below a limit?

Install from this checkout with `python -m pip install .`. Use Python 3.10+ and a trusted, isolated server. The shell examples use Bash. Choose new output paths and keep reports private. See [capture and server requirements](BENCHMARKS.md) and [security](SECURITY.md).

## Collect and rank

```sh
prefillscope sweep --engine vllm --model MODEL --levels 1 2 4 8 \
  --requests 32 --repeats 4 --warmup 2 --max-tokens 64 --variant baseline --out trials
prefillscope optimize trials/*.json --max-p95-ms 800 --max-p95-tpot-ms 60 \
  --max-error-rate 0 --usd-per-hour 1.50 --html decision.html > decision.json
```

Replace MODEL with the local served name. The budgets and USD rate are illustrative. Use `--engine sglang`, `llamacpp` or `ollama` for other supported transports. Client concurrency limits simultaneous calls. It does not set server batch size. A sweep freezes prompts, rotates the first level each round and repeats warmups before every measured burst. It does not reset the server cache. Sweep defaults are 32 requests and three repeats. Use `--prompts file.jsonl` instead of `--requests` for a fixed approved workload.

For a cache or batch comparison, change exactly one server setting yourself, record the server command and rerun the same sweep with `--variant cache-off --out changed`. Pass `trials/*.json changed/*.json` to optimize. Names label configurations and cannot verify the server's settings. Interleave experiment blocks when possible to limit drift. Use distinct names for every setting. Do not pool repeats from unrelated machines.

## Decision rule

1. Require matching schema 1, prompt fingerprint, ordered request IDs, burst size, model identifier, token cap, warmups, CPU-reference or server family, Python version, architecture and timeout. Older files omit the timeout. Unknown and known deadlines cannot be mixed. The same model name cannot establish identical weights, templates, tokenization, hardware or output quality. Verify those separately.
2. Group by engine, variant (default `default`) and concurrency. Require three distinct measurements per group and 20 successful requests **per run** by default. Override with `--min-runs` and `--min-successes` for exploratory checks. The digest covers elapsed time and ordered request measurements, excluding labels and summaries. It catches copied observations and cannot authenticate data. Runs are displayed in digest order.
3. For successful requests, add client queue time to dispatch TTFT before taking nearest-rank p95 (rank ceil(0.95 × n)). Apply every specified upper bound to **each** run, allowing equality. Errors count against the per-run error fraction, zero by default. Reject missing evidence for any required metric. One bad repeat can disqualify a candidate. Failures still consume wall time.
4. Recompute each run's output rate from successful server-reported token counts divided by total measured burst seconds. Missing or zero counts on any success disqualify that run. Rank feasible groups by descending median rate, then lower worst p95, lower concurrency and lexical ID. The Pareto list contains feasible groups where no other group is at least as good on both rate and tail and strictly better on one. Other budgets only filter eligibility.
5. Inspect min and max rates, repeat values and exclusions before acting. Three repeats describe variability poorly. These are observed ranges without a statistical confidence guarantee. At 20 successes p95 is the second slowest result. Collect larger independent holdout runs, particularly near a threshold or when ranges overlap. Results apply only to measured bursts and configurations. They do not predict steady-state capacity or joint per-request SLO attainment.

The optional TPOT proxy takes p95 over per-request (completion latency − dispatch TTFT) / (reported output tokens − 1). It includes stream termination overhead. One-token outputs make that run's proxy unavailable. Buffering and hidden tokens can distort it. Individual inter-token gaps are unobserved.

With a constant deployment USD/hour rate, estimated cost equals hourly rate × total measured milliseconds / 3,600,000 across repeats. Divide by successful requests or successful output tokens in millions. This assumes continuous use at measured load. Warmup, idle capacity, storage, networking and other charges are excluded. Do not compare heterogeneous hardware at one price.

## Exit codes and limits

Both commands return 0 on success. A sweep returns 1 after saving measured failures. Optimize returns 1 with a null recommendation when nothing qualifies. Invalid input or I/O failure returns 2. A failed warmup aborts a sweep and earlier files may remain. Use a new directory to repeat the experiment. Check exit codes before consuming JSON. Shell redirection can truncate existing files.

Sweep allows 1–32 distinct concurrency values between 1 and the smaller of 32 and the prompt count, up to 64 total runs. Optimize reads up to 128 regular JSON files of 1 MiB each, with at most 1,000 rows per run. It accepts existing bench files. For a single old run, explicitly lower the evidence thresholds to inspect it. Treat model names, variant labels and workload fingerprints as sensitive.

## Reproduce the CPU example

```sh
python -m pip install '.[verify]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
prefillscope sweep --engine numpy-kv --requests 32 --max-tokens 16 --warmup 2 \
  --levels 1 2 4 --repeats 3 --out fresh
prefillscope optimize fresh/*.json --max-p95-ms 200
prefillscope optimize benchmarks/burst/*.json --max-p95-ms 200 --html recorded.html
```

The [recorded runs](benchmarks/burst/) used Python 3.12.16, NumPy 2.3.5 and TinyDecoder seed 7 on a shared Linux x86-64 environment reporting AMD EPYC 9V74 and nine available logical CPUs. Each run used the same 32 synthetic prompts and produced 512 tokens. All 288 measured requests succeeded. The 200 ms budget was chosen after collection to illustrate filtering.

| Clients | Median output tok/s | Observed range | Worst burst p95 TTFT |
| ---: | ---: | ---: | ---: |
| 1 | 3,482 | 3,178–3,489 | 152.89 ms |
| 2 | 2,221 | 1,984–2,255 | 247.58 ms |
| 4 | 1,994 | 1,900–2,113 | 255.37 ms |

One client dominated the other two levels on both measures. This small CPU reference shares one Python process across workers. These results cannot establish a cause for the slowdown or predict trained-model server behavior.

## GPU validation protocol

Use an isolated Linux host with an existing trained model and local server. Record the accelerator model and count, driver, server version and flags, weights revision and quantization, chat template, prompt set, power mode and cache state. Keep unrelated GPU activity off the host. Confirm the served model is local and produces visible text. Verify the server's usage counts against its logs using synthetic inputs.

```sh
/usr/bin/nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
prefillscope sweep --engine vllm --model MODEL --variant baseline --gpu \
  --requests 128 --max-tokens 128 --levels 1 2 4 8 --repeats 4 --warmup 2 --out gpu
prefillscope optimize gpu/*.json --min-runs 4 --min-successes 128 \
  --max-p95-ms 1500 --max-gpu-mib 5500 --html gpu.html > gpu-decision.json
```

Substitute appropriate limits for the host. Inspect sample counts and compare with an independent device monitor. The sampler sums memory used across visible devices roughly every 200 ms plus command time. Samples may miss peaks or include other processes. A missing reading cannot pass a requested memory cap. Sampling alone cannot certify memory safety. Repeat on a fresh held-out workload, then compare the chosen setting with its nearest alternative. Run SGLang separately with the same protocol. No GPU results are included here.
