# Community benchmark on NVIDIA GeForce RTX 3060 Ti

Measured on 2026-12-31 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060 Ti, 8 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2696 v4 @ 2.20GHz (22 cores, 44 threads); installed RAM: 95.9 GiB; storage: SAMSUNG MZVLB1T0HALR-000H2 SSD/NVMe; ST2000DM001-1CH164 HDD/SATA; SanDisk SSD PLUS 240 GB SSD/SATA; ST4000DM004-2U9104 HDD/SATA
- OS: Windows 11 (10.0.26100); GPU driver: 621.47; CUDA (driver supports up to): 13.5
- PolyStrata: project 0.1.66, commit 20461fd2; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=200.00, power_draw_w=156.37, pcie=gen3 x16, pstate=P2, temp_c=63.91
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: swift-qwen4-35b-a3b-gsq-rco-q4_k_s
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-poly.exe --model Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf --max-context 32768 --expert-profile expert-profile.txt --conversation-cache-mib auto --kv q8_0 --vram-reserve-mib 640
```

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a PolyStrata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 69.3 (62.4-76.1) | 0.46 (0.43-0.48) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1379.2 (1365.3-1387.4) | not measured | 2.95 (2.93-2.97) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2159.2 (2135.6-2166.4) | not measured | 7.57 (7.47-7.57) |
| agent session, follow-up turns | 14937 (14920-14962) at the last turn | see below | up to 64 | 3 | see below | 67.5 (56.3-77.0) | 2.84 (2.04-3.89) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.0 % (69.0-69.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14178 (14178-14179) new tokens of the files are read once); first turn (nothing cached) first token: 0.88 s (0.87-1.14). Corpus: `repo_docs` (db5b617cae17) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 619.5 | 1.141 | 64.7 |
| 1 | 4064 | 557 | 3507 | 1197.8 | 2.946 | 61.5 |
| 2 | 5705 | 4107 | 1598 | 776.1 | 2.082 | 56.3 |
| 3 | 9084 | 5753 | 3331 | 1118.9 | 3.002 | 57.1 |
| 4 | 11933 | 9134 | 2799 | 1033.2 | 2.756 | 58.7 |
| 5 | 14920 | 11972 | 2948 | 1045.2 | 2.845 | 63.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 119 s.
