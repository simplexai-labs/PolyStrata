# Community benchmark on NVIDIA GeForce RTX 3060

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060, 12 GiB VRAM
- CPU: Intel(R) Xeon(R) W-2145 CPU @ 3.70GHz (8 cores, 16 threads); installed RAM: 63.6 GiB; storage: TEAM TM8FP6512G SSD/NVMe; WDC WD4005FZBX-00K5WB0 HDD/SATA; T-FORCE 1TB SSD/SATA
- OS: Windows 11 (10.0.26300); GPU driver: 591.59; CUDA (driver supports up to): 13.1
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=162.17, pcie=gen3 x16, pstate=P2, temp_c=66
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
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 114.5 (97.3-149.1) | 0.27 (0.25-0.27) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 1801.3 (1683.5-1806.3) | not measured | 2.25 (2.25-2.40) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2137.0 (2027.6-2149.1) | not measured | 7.54 (7.50-7.97) |
| agent session, follow-up turns | 14950 (14942-14956) at the last turn | see below | up to 64 | 3 | see below | 104.8 (87.7-116.4) | 2.44 (1.50-2.62) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.7 % (68.7-68.7); earlier-turn tokens read again per session: 251 (243-257) (earlier turns that the cache did not hold; the 14125 (14125-14125) new tokens of the files are read once); first turn (nothing cached) first token: 0.78 s (0.78-0.82). Corpus: `repo_docs` (7787e1a9c0f9) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 746.5 | 0.822 | 118.3 |
| 1 | 4118 | 602 | 3516 | 1463.9 | 2.424 | 103.2 |
| 2 | 5768 | 4111 | 1657 | 1138.0 | 1.512 | 110.1 |
| 3 | 9120 | 5761 | 3359 | 1307.0 | 2.594 | 108.1 |
| 4 | 11966 | 9113 | 2853 | 1272.1 | 2.267 | 89.3 |
| 5 | 14956 | 11959 | 2997 | 1190.3 | 2.538 | 87.7 |

### Concurrency: 2 clients

Total 87.5 tok/s (84.3-88.9); first token p50 1.027 s, p95 1.826 s; request latency p50 2.211 s, p95 3.009 s; errors 0. Server parallel slots: 1 (requests beyond that wait their turn).

### Skipped and failed

- skipped 32K: the context is 32768 tokens

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 100 s.
