# Community benchmark on NVIDIA GeForce RTX 3060

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060, 12 GiB VRAM
- CPU: Intel(R) Xeon(R) W-2145 CPU @ 3.70GHz (8 cores, 16 threads); installed RAM: 63.6 GiB; storage: TEAM TM8FP6512G SSD/NVMe; WDC WD4005FZBX-00K5WB0 HDD/SATA; T-FORCE 1TB SSD/SATA
- OS: Windows 11 (10.0.26300); GPU driver: 591.59; CUDA (driver supports up to): 13.1
- PolyStrata: project 0.1.66, commit not a git checkout; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=150.32, pcie=gen3 x16, pstate=P2, temp_c=64
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 56.6 (43.8-81.3) | 0.31 (0.30-0.38) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1226.5 (378.2-1232.9) | not measured | 3.31 (3.29-10.65) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1646.7 (813.6-1647.3) | not measured | 9.89 (9.82-19.77) |
| agent session, follow-up turns | 14920 (14918-14936) at the last turn | see below | up to 64 | 3 | see below | 83.3 (62.1-97.7) | 3.15 (2.12-3.45) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.0 % (69.0-69.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14136 (14136-14136) new tokens of the files are read once); first turn (nothing cached) first token: 0.94 s (0.89-1.08). Corpus: `repo_docs` (7787e1a9c0f9) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 548.6 | 1.077 | 66.2 |
| 1 | 4049 | 559 | 3490 | 1070.6 | 3.275 | 62.1 |
| 2 | 5711 | 4112 | 1599 | 759.2 | 2.14 | 70.2 |
| 3 | 9079 | 5774 | 3305 | 972.4 | 3.451 | 83.3 |
| 4 | 11930 | 9131 | 2799 | 966.6 | 2.921 | 81.3 |
| 5 | 14936 | 11988 | 2948 | 925.9 | 3.208 | 77.0 |

### Concurrency: 2 clients

Total 63.7 tok/s (52.1-68.9); first token p50 1.38 s, p95 2.829 s; request latency p50 3.049 s, p95 4.69 s; errors 0. Server parallel slots: 1 (requests beyond that wait their turn).

### Skipped and failed

- skipped 32K: the context is 32768 tokens

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 158 s.
