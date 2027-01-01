# Community benchmark on NVIDIA GeForce RTX 3060 Ti

Measured on 2026-12-31 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060 Ti, 8 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2696 v4 @ 2.20GHz (22 cores, 44 threads); installed RAM: 95.9 GiB; storage: SAMSUNG MZVLB1T0HALR-000H2 SSD/NVMe; ST2000DM001-1CH164 HDD/SATA; SanDisk SSD PLUS 240 GB SSD/SATA; ST4000DM004-2U9104 HDD/SATA
- OS: Windows 11 (10.0.26100); GPU driver: 621.47; CUDA (driver supports up to): 13.5
- PolyStrata: project 0.1.66, commit 20461fd2; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=200.00, power_draw_w=132.11, pcie=gen3 x16, pstate=P2, temp_c=62.03
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: swift-qwen4-35b-a3b-gsq-rco-q4_k_s
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-poly.exe --model Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf --max-context 262144 --expert-profile expert-profile.txt --conversation-cache-mib auto --kv q8_0 --vram-reserve-mib 640 --vram-pool --threads 32 --prompt-batch 2048 --defer-rank 4 --draft-model model.safetensors --draft-vocab-file draft_vocab_latin.bin --draft-head-q4 --draft-cache-boost 4 --stage-ring 1 --stage-next 1 --kv-block-cache --kv-block-stage-above 128000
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 94.5 (73.1-123.7) | 0.94 (0.91-0.97) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1136.5 (1122.9-1148.6) | not measured | 3.60 (3.53-3.64) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2098.8 (2043.7-2132.3) | not measured | 7.90 (7.60-7.93) |
| agent session, follow-up turns | 14936 (14934-14968) at the last turn | see below | up to 64 | 3 | see below | 83.9 (73.9-102.2) | 3.34 (2.56-3.57) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.0 % (69.0-69.1); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14178 (14178-14179) new tokens of the files are read once); first turn (nothing cached) first token: 1.25 s (1.25-1.57). Corpus: `repo_docs` (db5b617cae17) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 422.2 | 1.57 | 79.9 |
| 1 | 4064 | 557 | 3507 | 1029.5 | 3.423 | 89.7 |
| 2 | 5703 | 4105 | 1598 | 598.9 | 2.699 | 83.9 |
| 3 | 9088 | 5757 | 3331 | 956.7 | 3.509 | 73.9 |
| 4 | 11936 | 9137 | 2799 | 845.9 | 3.337 | 81.6 |
| 5 | 14934 | 11986 | 2948 | 884.1 | 3.366 | 75.9 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 129 s.
