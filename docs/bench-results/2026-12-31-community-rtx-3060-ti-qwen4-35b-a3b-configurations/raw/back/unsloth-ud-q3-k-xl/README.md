# Community benchmark on NVIDIA GeForce RTX 3060 Ti

Measured on 2026-12-31 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060 Ti, 8 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2696 v4 @ 2.20GHz (22 cores, 44 threads); installed RAM: 95.9 GiB; storage: SAMSUNG MZVLB1T0HALR-000H2 SSD/NVMe; ST2000DM001-1CH164 HDD/SATA; SanDisk SSD PLUS 240 GB SSD/SATA; ST4000DM004-2U9104 HDD/SATA
- OS: Windows 11 (10.0.26100); GPU driver: 621.47; CUDA (driver supports up to): 13.5
- PolyStrata: project 0.1.66, commit 20461fd2; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=200.00, power_draw_w=157.18, pcie=gen3 x16, pstate=P2, temp_c=64.16
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q3_k_xl
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-poly.exe --model Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf --max-context 32768 --expert-profile expert-profile.txt --conversation-cache-mib auto --kv q8_0 --vram-reserve-mib 640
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 69.1 (61.7-74.5) | 0.48 (0.45-0.56) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1373.7 (1312.0-1388.7) | not measured | 2.94 (2.92-3.11) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2182.7 (2144.2-2186.9) | not measured | 7.51 (7.41-7.52) |
| agent session, follow-up turns | 14961 (14930-14963) at the last turn | see below | up to 64 | 3 | see below | 69.2 (56.5-74.3) | 2.88 (2.02-3.85) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.0 % (69.0-69.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14179 (14178-14179) new tokens of the files are read once); first turn (nothing cached) first token: 0.88 s (0.86-1.16). Corpus: `repo_docs` (db5b617cae17) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 607.7 | 1.155 | 62.9 |
| 1 | 4066 | 559 | 3507 | 1219.7 | 2.893 | 56.5 |
| 2 | 5728 | 4129 | 1599 | 794.9 | 2.038 | 60.6 |
| 3 | 9116 | 5785 | 3331 | 1135.3 | 2.959 | 64.4 |
| 4 | 11967 | 9168 | 2799 | 1067.6 | 2.67 | 69.2 |
| 5 | 14961 | 12013 | 2948 | 771.0 | 3.853 | 64.1 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 120 s.
