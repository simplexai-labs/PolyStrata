# Four Qwen4-35B-A3B files on an RTX 3060 Ti: setup defaults (.back) vs tuned configuration

Measured on 2026-12-31 by `tools/strata_bench.py` (community suite 1: 3 runs per test, medians and ranges) on one machine, on the same day, with one freshly started engine per configuration. Speeds are the engine's own timings; time to first token is measured by the client over HTTP. This is a speed and setup comparison, not a quality test and not the standard protocol.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060 Ti, 8 GiB VRAM (PCIe gen3 x16; power limit 200.00 W)
- CPU: Intel(R) Xeon(R) CPU E5-2696 v4 @ 2.20GHz (22 cores, 44 threads); installed RAM: 95.9 GiB; storage: SAMSUNG MZVLB1T0HALR-000H2 SSD/NVMe; ST2000DM001-1CH164 HDD/SATA; SanDisk SSD PLUS 240 GB SSD/SATA; ST4000DM004-2U9104 HDD/SATA
- OS: Windows 11 (10.0.26100); GPU driver: 621.47; CUDA (driver supports up to): 13.5; engine built for CUDA 13.0
- PolyStrata: project 0.1.66, commit `20461fd2`; engine 0.1.66
- GPU detail after the runs (near idle): power_draw_w=157.18, pstate=P2, temp_c=64.16
- Background workloads: not recorded (a desktop used the card before the runs); no other benchmark ran at the same time.

## Models and the two configuration files

Four Qwen4-35B-A3B GGUF files were tested, each with two configurations: the earlier setup-default configuration used for the `.back` runs and the tuned configuration used now:

| Model file | Quantization | Configuration file compared |
| --- | --- | --- |
| Unsloth `Qwen4-35B-A3B-UD-Q4_K_XL` | UD-Q4_K_XL | `strata-qwen4-ud-q4_k_xl.json` |
| Unsloth `Qwen4-35B-A3B-UD-Q3_K_XL` | UD-Q3_K_XL | `strata-qwen4-ud-q3_k_xl.json` |
| Swift `Swift-Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL` | Q3_K_XL | `strata-qwen4-swift-qwen4-35b-a3b-gsq-rco-q3_k_xl.json` |
| Swift `Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S` | Q4_K_S | `strata-qwen4-swift-qwen4-35b-a3b-gsq-rco-q4_k_s.json` |

For each model:

- **back** is the earlier setup-default configuration: `--max-context 32768`, `--expert-profile`, `--conversation-cache-mib auto`, `--kv q8_0`, `--vram-reserve-mib 640`; no draft model, no `user_args`, no custom `env`.
- **current** is the tuned configuration: base `args` with `--max-context 262144`, `--expert-profile`, `--conversation-cache-mib auto`, `--kv q8_0`, `--vram-reserve-mib 640`, plus `user_args`: `--vram-pool`, `--threads 32`, `--prompt-batch 2048`, `--defer-rank 4`, DFlash2 draft (`--draft-model`, `--draft-vocab-file draft_vocab_latin.bin`, `--draft-head-q4`, `--draft-cache-boost 4`), `--stage-ring 1`, `--stage-next 1`, `--kv-block-cache`, `--kv-block-stage-above 128000`; `env` is empty.

Both use the same model file, expert profile and KV type; the context size and drafting path differ as well as the tuning flags, so this compares the two complete configurations, not one setting in isolation.

## Method

Run by `python tools/strata_bench.py --config <file> --out <dir> --quiet`; the tool started a fresh PolyStrata server for each configuration, waited for the model to be ready, and stopped it after the suite. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag so the conversation cache cannot help the fresh prompt tests. The tests are the three short chat questions, fresh 4,020-token and 16,058-token prompts, and a five-turn agent session (three sessions, up to 64 new tokens per turn). Thinking is off for the suite and temperature is 0. Per-request data is in `results.json`; the tool's own report for each run is under `raw/`.

## Results: all eight runs

| Model | Quant | Config | Context | Short chat decode tok/s | 4K prompt prefill tok/s | 16K prompt prefill tok/s | Agent follow-up decode tok/s | Agent cache hit | Agent TTFT s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Swift Qwen4-35B-A3B | Q3_K_XL | back | 32768 | 72.2 (66.8-78.1) | 1442.3 (1424.4-1452.2) | 2141.8 (2129.7-2152.2) | 68.6 (56.9-78.3) | 69.0 % | 2.71 |
| Swift Qwen4-35B-A3B | Q4_K_S | back | 32768 | 69.3 (62.4-76.1) | 1379.2 (1365.3-1387.4) | 2159.2 (2135.6-2166.4) | 67.5 (56.3-77.0) | 69.0 % | 2.84 |
| Unsloth Qwen4-35B-A3B | UD-Q4_K_XL | back | 32768 | 60.7 (53.1-66.6) | 1177.9 (1172.7-1180.5) | 1978.0 (1971.7-1981.7) | 59.9 (50.1-68.2) | 69.0 % | 3.43 |
| Unsloth Qwen4-35B-A3B | UD-Q3_K_XL | back | 32768 | 69.1 (61.7-74.5) | 1373.7 (1312.0-1388.7) | 2182.7 (2144.2-2186.9) | 69.2 (56.5-74.3) | 69.0 % | 2.88 |
| Swift Qwen4-35B-A3B | Q3_K_XL | current | 262144 | 89.5 (71.5-133.3) | 1184.7 (1074.5-1193.3) | 2070.2 (1965.2-2099.6) | 87.4 (71.7-95.1) | 69.0 % | 3.28 |
| Swift Qwen4-35B-A3B | Q4_K_S | current | 262144 | 94.5 (73.1-123.7) | 1136.5 (1122.9-1148.6) | 2098.8 (2043.7-2132.3) | 83.9 (73.9-102.2) | 69.0 % | 3.34 |
| Unsloth Qwen4-35B-A3B | UD-Q4_K_XL | current | 262144 | 89.1 (70.8-117.3) | 1010.0 (1001.0-1015.3) | 1915.0 (1913.6-1981.1) | 79.3 (68.7-92.4) | 69.0 % | 3.85 |
| Unsloth Qwen4-35B-A3B | UD-Q3_K_XL | current | 262144 | 88.4 (73.0-117.6) | 1209.9 (1143.5-1215.8) | 2183.2 (2151.9-2183.5) | 81.6 (73.6-86.3) | 69.0 % | 3.32 |

Ranges are min-max over the requests of that run. `Agent follow-up decode` and `Agent TTFT` cover the follow-up turns of the three agent sessions (15 turns); cache hit is the median over the sessions.

## Classification: ranking by speed

The relative score is the unweighted mean of the four speed medians (short chat decode, 4K prefill, 16K prefill and agent follow-up decode), each divided by the best value of its column and multiplied by 100. It is a simple summary of this machine and suite, not a quality ranking.

| Rank | Model | Quant | Config | Chat tok/s | 4K prefill tok/s | 16K prefill tok/s | Agent decode tok/s | Relative score |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Swift Qwen4-35B-A3B | Q3_K_XL | current | 89.5 | 1184.7 | 2070.2 | 87.4 | 92.9 |
| 2 | Swift Qwen4-35B-A3B | Q4_K_S | current | 94.5 | 1136.5 | 2098.8 | 83.9 | 92.7 |
| 3 | Unsloth Qwen4-35B-A3B | UD-Q3_K_XL | current | 88.4 | 1209.9 | 2183.2 | 81.6 | 92.7 |
| 4 | Swift Qwen4-35B-A3B | Q3_K_XL | back | 72.2 | 1442.3 | 2141.8 | 68.6 | 88.2 |
| 5 | Unsloth Qwen4-35B-A3B | UD-Q3_K_XL | back | 69.1 | 1373.7 | 2182.7 | 69.2 | 86.9 |
| 6 | Swift Qwen4-35B-A3B | Q4_K_S | back | 69.3 | 1379.2 | 2159.2 | 67.5 | 86.3 |
| 7 | Unsloth Qwen4-35B-A3B | UD-Q4_K_XL | current | 89.1 | 1010.0 | 1915.0 | 79.3 | 85.7 |
| 8 | Unsloth Qwen4-35B-A3B | UD-Q4_K_XL | back | 60.7 | 1177.9 | 1978.0 | 59.9 | 76.3 |

## Effect of the tuned configuration on each model (current vs back)

| Model | Quant | Short chat decode | 4K prefill | 16K prefill | Agent follow-up decode |
| --- | --- | --- | --- | --- | --- |
| Swift Qwen4-35B-A3B | Q3_K_XL | 89.5 vs 72.2 (+24.0%) | 1184.7 vs 1442.3 (-17.9%) | 2070.2 vs 2141.8 (-3.3%) | 87.4 vs 68.6 (+27.4%) |
| Swift Qwen4-35B-A3B | Q4_K_S | 94.5 vs 69.3 (+36.4%) | 1136.5 vs 1379.2 (-17.6%) | 2098.8 vs 2159.2 (-2.8%) | 83.9 vs 67.5 (+24.3%) |
| Unsloth Qwen4-35B-A3B | UD-Q4_K_XL | 89.1 vs 60.7 (+46.8%) | 1010.0 vs 1177.9 (-14.3%) | 1915.0 vs 1978.0 (-3.2%) | 79.3 vs 59.9 (+32.4%) |
| Unsloth Qwen4-35B-A3B | UD-Q3_K_XL | 88.4 vs 69.1 (+27.9%) | 1209.9 vs 1373.7 (-11.9%) | 2183.2 vs 2182.7 (+0.0%) | 81.6 vs 69.2 (+17.9%) |

The tuned configuration uses DFlash2 drafting and a larger context; the exact per-run ranges are in the table above and in each `raw/` report; no requests failed or were skipped in these fresh runs.

## Quantization layout of the files (GGUF headers only)

Read with `terminal/tools/quantscope.py` (no inference; bits per weight are the header's storage types, not a quality measurement):

| File | File size | Weights | Bits/weight overall | Routed experts | PLE table |
| --- | ---: | ---: | ---: | --- | --- |
| Swift Q3_K_XL | 40.52 GB | 56.38 B | 5.75 | 3.69 (Q3 class: Q3_K/IQ4_XS/Q4_K/Q2_K) | Q8_0, 21.80 GB |
| Swift Q4_K_S | 42.67 GB | 56.38 B | 6.06 | 4.22 (IQ4_XS/Q4_K/Q3_K/Q2_K) | Q8_0, 21.80 GB |
| Unsloth UD-Q4_K_XL | 36.61 GB | 56.38 B | 5.19 | 5.32 (Q5_K/Q4_K/Q6_K) | IQ4_NL, 11.56 GB |
| Unsloth UD-Q3_K_XL | 41.11 GB | 56.38 B | 5.83 | 4.02 (Q4 class: Q4_K/IQ3_S/IQ4_XS) | Q8_0, 21.80 GB |

This table does not measure output quality; see `terminal/tools/quant_quality.py` and `docs/QUANTS.md` for the KL/top-1 yardstick (which needs a Q8_0 reference run not present on this machine).

## Correctness and limitations

- Speed-only community suite (1): no correctness/quality test, no standard-protocol claim.
- One machine, one day, three runs per cell; the GPU drives a desktop and background load was not controlled. Different models, contexts and drafting paths are compared as complete configurations, not as isolated flags.
- Every run used a fresh engine (`started_server: true` in `results.json`); no requests failed or were skipped.

## Files

- `raw/back/<model>/` and `raw/current/<model>/`: the tool's per-run `README.md`, `results.json` and `engine-log-excerpt.txt` for the fresh 2026-12-31 runs.
