# Community benchmark on NVIDIA GeForce RTX 3060

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060, 12 GiB VRAM
- CPU: Intel(R) Xeon(R) W-2145 CPU @ 3.70GHz (8 cores, 16 threads); installed RAM: 63.6 GiB; storage: TEAM TM8FP6512G SSD/NVMe; WDC WD4005FZBX-00K5WB0 HDD/SATA; T-FORCE 1TB SSD/SATA
- OS: Windows 11 (10.0.26300); GPU driver: 591.59; CUDA (driver supports up to): 13.1
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=149.07, pcie=gen3 x16, pstate=P2, temp_c=66
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen3.6-35b-a3b-ud-q3_k_m
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --clients 2 --long` against the HTTP API of a PolyStrata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 119.1 (94.0-139.6) | 0.29 (0.27-0.44) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 1793.7 (1781.7-1794.7) | not measured | 2.28 (2.26-2.28) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2064.1 (2063.0-2064.7) | not measured | 7.81 (7.80-7.85) |
| agent session, follow-up turns | 14953 (14942-14961) at the last turn | see below | up to 64 | 3 | see below | 103.1 (91.9-113.2) | 2.56 (1.47-2.63) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.7 % (68.7-68.7); earlier-turn tokens read again per session: 248 (237-256) (earlier turns that the cache did not hold; the 14131 (14131-14131) new tokens of the files are read once); first turn (nothing cached) first token: 0.86 s (0.85-0.94). Corpus: `repo_docs` (53cd19872111) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 677.6 | 0.939 | 127.2 |
| 1 | 4136 | 602 | 3534 | 1418.3 | 2.537 | 94.9 |
| 2 | 5774 | 4129 | 1645 | 1138.7 | 1.502 | 109.3 |
| 3 | 9123 | 5767 | 3356 | 1297.7 | 2.628 | 99.9 |
| 4 | 11965 | 9116 | 2849 | 1271.8 | 2.278 | 103.3 |
| 5 | 14953 | 11958 | 2995 | 1175.0 | 2.586 | 99.2 |

### Concurrency: 2 clients

Total 86.1 tok/s (82.0-86.8); first token p50 1.056 s, p95 1.926 s; request latency p50 2.245 s, p95 3.083 s; errors 0. Server parallel slots: 1 (requests beyond that wait their turn).

### Skipped and failed

- skipped 32K: the context is 32768 tokens

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 102 s.
