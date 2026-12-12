#### Report-template Results table (Swift, B: strata_bench.py, results.json)

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Swift-Qwen4-35B-A3B Q4_K_XL, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 70.6 (58.1-83.4) | 0.90 (0.83-1.39) |
| Swift-Qwen4-35B-A3B Q4_K_XL, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 937.2 (899.7-1031.7) | not measured | 4.47 (4.36-4.99) |
| Swift-Qwen4-35B-A3B Q4_K_XL, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1296.5 (1215.3-1317.1) | not measured | 12.99 (12.95-13.84) |
| Swift-Qwen4-35B-A3B Q4_K_XL, agent session, follow-up turns | 14914 (14886-14941) at the last turn | 11966 (11938-11993) at the last turn | up to 64 | 3 | 806.2 (663.0-839.2) | 75.7 (58.1-89.6) | 4.37 (2.99-4.83) |

#### Headline: Swift (this run) and Qwen4 (same-day official run, copied from 2026-12-12-rx6700xt-poly13-official)

| Model | Short-prompt decode | ~31K prefill | ~31K decode | MTP acceptance (A, median) | B chat decode | B 4K prefill | B 16K prefill | B agent decode | B 2-client total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Swift-Qwen4-35B-A3B Q4_K_XL (UNOFFICIAL) | 63.0 | 1,261 | 66.9 | 77.4% | 70.6 | 937 | 1,296 | 75.7 | 45.0 |
| Qwen4-35B-A3B UD-Q4_K_XL (official) | 63.6 | 1,264 | 68.0 | 79.0% | 70.4 | 948 | 1,278 | 74.5 | 45.3 |

#### Same-session strata_bench pairs (Qwen4 load, then Swift load; each from its own expert-profile snapshot)

| strata_bench | Qwen4 per load | Swift per load | Qwen4 median | Swift median | Swift vs Qwen4 |
| --- | --- | --- | ---: | ---: | ---: |
| chat decode | 63.8 / 69.0 / 69.2 | 68.9 / 66.5 / 69.3 | 69.0 | 68.9 | -0.1% |
| agent decode | 63.9 / 72.4 / 69.0 | 70.8 / 70.4 / 71.2 | 69.0 | 70.8 | +2.6% |
| 2-client total | 46.7 / 45.1 / 43.2 | 44.7 / 45.5 / 45.5 | 45.1 | 45.5 | +0.7% |
| 4K prefill | 1008.9 / 929.5 / 909.9 | 1009.0 / 947.5 / 946.0 | 929.5 | 947.5 | +1.9% |
| 16K prefill | 1246.5 / 1268.6 / 1194.0 | 1230.0 / 1267.4 / 1284.9 | 1246.5 | 1267.4 | +1.7% |

Pair 1: worst single-metric gap 10.8%
Pair 2: worst single-metric gap 3.6%
Pair 3: worst single-metric gap 7.6%

#### Needle (needle_bench.py: 32k at 10/50/90, then the ladder 8k, 16k, 32k at 10/50/90)

| Model | Found | Largest prompt, tokens |
| --- | ---: | ---: |
| Swift-Qwen4-35B-A3B Q4_K_XL | 12 of 12 | 28,045 |
| Qwen4-35B-A3B UD-Q4_K_XL | 12 of 12 | 28,045 |

#### Quick quality, thinking ON (GSM8K test 0-4, HumanEval 0-4; one sample each, temperature 0.6)

| Prompt | Swift correct | Swift thinking tokens | Qwen4 correct | Qwen4 thinking tokens |
| --- | --- | ---: | --- | ---: |
| gsm8k-test-0 | yes | 24 | yes | 24 |
| gsm8k-test-1 | yes | 16 | yes | 23 |
| gsm8k-test-2 | yes | 295 | yes | 213 |
| gsm8k-test-3 | yes | 106 | yes | 89 |
| gsm8k-test-4 | yes | 43 | yes | 74 |
| HumanEval/0 | yes | 10 | yes | 19 |
| HumanEval/1 | yes | 126 | yes | 19 |
| HumanEval/2 | yes | 31 | yes | 122 |
| HumanEval/3 | yes | 3 | yes | 3 |
| HumanEval/4 | yes | 147 | yes | 89 |
| **Total** | **10/10** | **801** | **10/10** | **675** |

Swift thought less on 4 prompts, more on 4, the same on 2.
