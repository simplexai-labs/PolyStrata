# Community benchmark on NVIDIA GeForce RTX 3060 Ti

Measured on 2026-12-31 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060 Ti, 8 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2696 v4 @ 2.20GHz (22 cores, 44 threads); installed RAM: 95.9 GiB; storage: SAMSUNG MZVLB1T0HALR-000H2 SSD/NVMe; ST2000DM001-1CH164 HDD/SATA; SanDisk SSD PLUS 240 GB SSD/SATA; ST4000DM004-2U9104 HDD/SATA
- OS: Windows 11 (10.0.26100); GPU driver: 621.47; CUDA (driver supports up to): 13.5
- PolyStrata: project 0.1.66, commit 20461fd2; engine 0.1.66
- GPU detail (after the run, near idle): power_limit_w=200.00, power_draw_w=128.13, pcie=gen3 x16, pstate=P2, temp_c=62.00
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q3_k_xl
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-poly.exe --model Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf --max-context 262144 --expert-profile expert-profile.txt --conversation-cache-mib auto --kv q8_0 --vram-reserve-mib 640 --vram-pool --threads 32 --prompt-batch 2048 --defer-rank 4 --draft-model model.safetensors --draft-vocab-file draft_vocab_latin.bin --draft-head-q4 --draft-cache-boost 4 --stage-ring 1 --stage-next 1 --kv-block-cache --kv-block-stage-above 128000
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 88.4 (73.0-117.6) | 0.95 (0.91-1.01) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1209.9 (1143.5-1215.8) | not measured | 3.36 (3.35-3.54) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2183.2 (2151.9-2183.5) | not measured | 7.50 (7.44-7.50) |
| agent session, follow-up turns | 14935 (14919-14939) at the last turn | see below | up to 64 | 3 | see below | 81.6 (73.6-86.3) | 3.32 (2.53-3.61) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.0 % (69.0-69.0); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14178 (14178-14178) new tokens of the files are read once); first turn (nothing cached) first token: 1.38 s (1.33-1.73). Corpus: `repo_docs` (db5b617cae17) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 379.3 | 1.73 | 90.7 |
| 1 | 4066 | 559 | 3507 | 1063.8 | 3.313 | 84.3 |
| 2 | 5709 | 4111 | 1598 | 621.2 | 2.628 | 78.5 |
| 3 | 9094 | 5763 | 3331 | 944.1 | 3.612 | 80.8 |
| 4 | 11944 | 9145 | 2799 | 845.3 | 3.382 | 85.7 |
| 5 | 14939 | 11991 | 2948 | 890.3 | 3.375 | 73.6 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 130 s.
