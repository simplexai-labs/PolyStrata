#### Speed: `polystrata.py benchmark --prompt-tokens N`, one N per fresh load, median (min–max)

| Config | Prompt, tokens | Loads | Prefill, tok/s | TTFT, s | Decode, tok/s | MTP kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 7,649 | 3 | 961.6 (960.6–966.5) | 8.4 (8.0–8.5) | 71.7 (71.3–74.0) | 80% |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 31,892 | 3 | 747.7 (745.2–749.4) | 42.9 (42.6–42.9) | 72.1 (67.0–73.4) | 75% |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 62,654 | 3 | 528.8 (527.1–530.5) | 118.8 (118.5–119.3) | 69.4 (66.4–71.9) | 74% |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 125,129 | 3 | 324.8 (324.7–325.3) | 385.6 (385.1–385.8) | 69.5 (67.7–72.0) | 73% |
| Qwen4-35B-A3B UD-Q4_K_XL, plain | 125,129 | 1 | 863.6 | 145.0 | 49.5 | 70% |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 7,637 | 3 | 1,074.7 (1,066.3–1,088.6) | 7.2 (7.2–7.3) | 97.5 (94.2–97.8) | 77% |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 31,880 | 3 | 830.1 (829.2–831.4) | 38.5 (38.5–38.6) | 101.9 (99.6–102.5) | 82% |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 62,642 | 3 | 565.2 (564.7–566.5) | 111.0 (110.7–111.1) | 102.7 (91.7–103.0) | 80% |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 125,117 | 3 | 338.9 (338.3–338.9) | 369.4 (369.3–370.0) | 102.3 (102.0–103.4) | 84% |
| Qwen3.6-35B-A3B UD-Q4_K_M, plain | 125,117 | 1 | 352.2 | 355.5 | 35.2 | 85% |

#### Recall: `terminal/tools/needle_bench.py --lengths 32k,64k,128k --depths 10,50,90`

| Config | Length (real prompt tokens) | Depths 10 / 50 / 90 % |
| --- | --- | --- |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 32k (28,044) | found / found / found |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 64k (53,907) | found / found / found |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 128k (107,785) | found / found / found |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 32k (28,033) | found / found / found |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 64k (53,896) | found / found / found |
| Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV | 128k (107,774) | found / found / found |
| Qwen4-35B-A3B UD-Q4_K_XL, plain | 128k (107,785) | found / found / found |
| Qwen3.6-35B-A3B UD-Q4_K_M, plain | 128k (107,774) | found / found / found |

#### Context ramp (`context-ramp/`): `polystrata.py benchmark --prompt-tokens N`, one fresh load per config, n = 1

| Config | Context | Prompt, tokens | Prefill, tok/s | TTFT, s | Decode, tok/s | MTP kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 196,608 | 176,888 | 247.5 | 715.1 | 68.8 | 75% |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 262,144 | 236,135 | 191.0 | 1,236.8 | 67.5 | 71% |
| Qwen4-35B-A3B UD-Q4_K_XL, plain | 262,144 | 236,135 | 716.6 | 329.7 | 36.6 | 75% |

#### Context ramp recall: `needle_bench.py --depths 50`, one fresh load per config

| Config | Context | Length (real prompt tokens) | Depth 50 % |
| --- | ---: | --- | --- |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 196,608 | 192k (160,485) | found |
| Qwen4-35B-A3B UD-Q4_K_XL, BasinKV | 262,144 | 256k (210,354) | found |
| Qwen4-35B-A3B UD-Q4_K_XL, plain | 262,144 | 256k (210,354) | found |
