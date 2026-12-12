#### Report-template Results table (strata_bench.py results.json), poly.13 official loads

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13, N1, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 58.1 (40.3-75.3) | 0.33 (0.28-0.44) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13, N1, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 1221.3 (386.7-1223.0) | not measured | 3.31 (3.31-10.41) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13, N1, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1672.7 (860.2-1673.5) | not measured | 9.76 (9.66-18.70) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13, N1, agent session, follow-up turns | 14927 (14923-14940) at the last turn | 11979 (11975-11992) at the last turn | up to 64 | 3 | 811.9 (661.8-1111.4) | 87.8 (68.7-99.1) | 3.29 (2.40-4.23) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13, N2, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 60.6 (45.1-76.2) | 0.31 (0.29-0.39) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13, N2, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 1223.4 (377.4-1225.3) | not measured | 3.32 (3.30-10.67) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13, N2, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1653.6 (783.3-1658.2) | not measured | 9.84 (9.75-20.52) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13, N2, agent session, follow-up turns | 14917 (14915-14929) at the last turn | 11969 (11967-11981) at the last turn | up to 64 | 3 | 951.7 (641.0-1112.1) | 87.5 (58.9-105.7) | 3.16 (2.11-5.37) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13, N3, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 61.0 (51.9-88.8) | 0.32 (0.29-0.34) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13, N3, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 1224.1 (378.1-1231.5) | not measured | 3.32 (3.28-10.65) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13, N3, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1657.2 (796.4-1658.6) | not measured | 9.81 (9.77-20.19) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13, N3, agent session, follow-up turns | 14929 (14922-14938) at the last turn | 11981 (11974-11990) at the last turn | up to 64 | 3 | 972.2 (747.5-1112.5) | 91.6 (69.6-100.4) | 3.15 (2.12-3.42) |

#### The same table for the poly.12 loads and the UNOFFICIAL older-shard loads

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.12, P1, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 55.6 (46.3-81.7) | 0.47 (0.41-0.72) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.12, P1, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 1022.6 (444.0-1091.3) | not measured | 3.99 (3.75-9.06) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.12, P1, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1213.1 (873.2-1240.2) | not measured | 13.39 (13.04-18.42) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.12, P1, agent session, follow-up turns | 14944 (14936-14948) at the last turn | 11996 (11988-12000) at the last turn | up to 64 | 3 | 747.2 (388.3-903.5) | 78.3 (73.4-87.3) | 4.16 (2.44-5.78) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.12, P2, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 65.8 (23.8-75.0) | 0.97 (0.45-5.49) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.12, P2, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 833.2 (711.3-944.1) | not measured | 4.89 (4.30-5.67) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.12, P2, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1233.7 (1199.1-1244.9) | not measured | 13.18 (12.99-13.42) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.12, P2, agent session, follow-up turns | 14929 (14894-14937) at the last turn | 11981 (11946-11989) at the last turn | up to 64 | 3 | 720.0 (445.1-895.7) | 79.4 (74.0-88.8) | 4.11 (2.49-5.52) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13 older shard 1 (UNOFFICIAL), O1, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 56.6 (43.8-81.3) | 0.31 (0.30-0.38) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13 older shard 1 (UNOFFICIAL), O1, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 1226.5 (378.2-1232.9) | not measured | 3.31 (3.29-10.65) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13 older shard 1 (UNOFFICIAL), O1, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1646.7 (813.6-1647.3) | not measured | 9.89 (9.82-19.77) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13 older shard 1 (UNOFFICIAL), O1, agent session, follow-up turns | 14920 (14918-14936) at the last turn | 11972 (11970-11988) at the last turn | up to 64 | 3 | 972.4 (759.2-1112.2) | 83.3 (62.1-97.7) | 3.15 (2.12-3.45) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13 older shard 1 (UNOFFICIAL), O2, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 60.9 (44.9-75.6) | 0.32 (0.29-0.40) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13 older shard 1 (UNOFFICIAL), O2, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 1231.8 (378.2-1237.0) | not measured | 3.30 (3.27-10.65) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13 older shard 1 (UNOFFICIAL), O2, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1640.7 (816.9-1653.6) | not measured | 9.93 (9.79-19.68) |
| Qwen4-35B-A3B UD-Q4_K_XL, poly.13 older shard 1 (UNOFFICIAL), O2, agent session, follow-up turns | 14918 (14918-14929) at the last turn | 11970 (11970-11981) at the last turn | up to 64 | 3 | 972.4 (758.6-1114.6) | 84.0 (68.3-92.6) | 3.15 (2.12-3.42) |

#### Headline: poly.12 against poly.13, per load and medians

| Metric | poly.12 per load (P1 / P2) | poly.13 per load (N1 / N2 / N3) | poly.12 median | poly.13 median | Change | poly.13 older shard 1, UNOFFICIAL (O1 / O2) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| strata_bench chat decode (tok/s) | 55.6 / 65.8 | 58.1 / 60.6 / 61.0 | 60.7 | 60.6 | -0.2% | 56.6 / 60.9 (-3.1%) |
| strata_bench 4K prompt (tok/s) | 1,022.6 / 833.2 | 1,221.3 / 1,223.4 / 1,224.1 | 927.9 | 1,223.4 | +31.8% | 1,226.5 / 1,231.8 (+0.5%) |
| strata_bench 16K prompt (tok/s) | 1,213.1 / 1,233.7 | 1,672.7 / 1,653.6 / 1,657.2 | 1,223.4 | 1,657.2 | +35.5% | 1,646.7 / 1,640.7 (-0.8%) |
| strata_bench agent decode (tok/s) | 78.3 / 79.4 | 87.8 / 87.5 / 91.6 | 78.8 | 87.8 | +11.4% | 83.3 / 84.0 (-4.7%) |
| strata_bench 2-client total (tok/s) | 37.7 / 36.7 | 65.5 / 64.6 / 64.9 | 37.2 | 64.9 | +74.6% | 63.7 / 61.7 (-3.5%) |
| polystrata.py short decode (tok/s) | 45.6 / 43.7 | 60.8 / 81.8 / 76.1 | 44.7 | 76.1 | +70.4% | not run |
| polystrata.py short TTFT (s) | 1.17 / 1.11 | 0.49 / 0.49 / 0.50 | 1.14 | 0.49 | -57.1% | not run |
| polystrata.py ~3K prefill (tok/s) | 455.9 / 464.2 | 713.5 / 1,037.0 / 1,035.0 | 460.0 | 1,035.0 | +125.0% | not run |
| polystrata.py ~3K decode (tok/s) | 65.5 / 63.1 | 69.1 / 72.1 / 76.7 | 64.3 | 72.1 | +12.1% | not run |
| polystrata.py ~10K prefill (tok/s) | 799.8 / 745.8 | 873.9 / 1,341.5 / 1,340.3 | 772.8 | 1,340.3 | +73.4% | not run |
| polystrata.py ~10K decode (tok/s) | 76.7 / 74.9 | 82.7 / 92.8 / 85.2 | 75.8 | 85.2 | +12.4% | not run |

#### Placement and memory per load

| Per load | N1 | O1 | P1 | N2 | O2 | P2 | N3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Experts in VRAM, of 10,496 | 3,647 | 3,647 | 3,731 | 3,647 | 3,647 | 3,731 | 3,647 |
| VRAM reserve, MiB | 960 | 960 | 383 | 960 | 960 | 383 | 960 |
| VRAM free after load, MiB | 995 | 1,003 | 347 | 1,003 | 1,003 | 347 | 1,003 |
| Desktop VRAM before load, MiB | 653 | 404 | 355 | 355 | 355 | 355 | 355 |
| Peak card VRAM during the run, MiB | 11,674 | 11,478 | 11,578 | 11,438 | 11,438 | 11,632 | 11,438 |
| Model load, s | 90 | 125 | 72 | 102 | 134 | 74 | 102 |

#### Needle

| Load | needle 32K, depths 10/50/90 | ladder 8K/16K/32K x 10/50/90 |
| --- | ---: | ---: |
| N1 | 3/3 | 9/9 |
| O1 | 3/3 | 9/9 |

#### Every metric (COMPARE.csv, recomputed)

| Tool | Case | Metric | Unit | poly.13 median (range, n) | poly.12 median (range, n) | Change | older shard, UNOFFICIAL (range, n) | vs poly.13 |
| --- | --- | --- | --- | --- | --- | ---: | --- | ---: |
| strata_bench --clients 2 --long | chat | decode median | tok/s | 60.6 (58.1-61, 3) | 60.7 (55.6-65.8, 2) | -0.2% | 58.75 (56.6-60.9, 2) | -3.1% |
| strata_bench --clients 2 --long | chat | first token median | s | 0.32 (0.31-0.33, 3) | 0.72 (0.47-0.97, 2) | -55.6% | 0.32 (0.31-0.32, 2) | -1.6% |
| strata_bench --clients 2 --long | prompt-4k | prompt | tok/s | 1223.4 (1221.3-1224.1, 3) | 927.9 (833.2-1022.6, 2) | +31.8% | 1229.15 (1226.5-1231.8, 2) | +0.5% |
| strata_bench --clients 2 --long | prompt-4k | first token | s | 3.32 (3.31-3.32, 3) | 4.44 (3.99-4.89, 2) | -25.2% | 3.3 (3.3-3.31, 2) | -0.5% |
| strata_bench --clients 2 --long | prompt-16k | prompt | tok/s | 1657.2 (1653.6-1672.7, 3) | 1223.4 (1213.1-1233.7, 2) | +35.5% | 1643.7 (1640.7-1646.7, 2) | -0.8% |
| strata_bench --clients 2 --long | prompt-16k | first token | s | 9.81 (9.76-9.84, 3) | 13.29 (13.18-13.39, 2) | -26.2% | 9.91 (9.89-9.93, 2) | +1.0% |
| strata_bench --clients 2 --long | agent | decode | tok/s | 87.8 (87.5-91.6, 3) | 78.85 (78.3-79.4, 2) | +11.4% | 83.65 (83.3-84, 2) | -4.7% |
| strata_bench --clients 2 --long | agent | conversation cache hit | % | 69.05 (69.03-69.05, 3) | 69.06 (69.04-69.07, 2) | -0.0% | 69.04 (69.04-69.04, 2) | -0.0% |
| strata_bench --clients 2 --long | agent | turn first token | s | 3.16 (3.15-3.29, 3) | 4.13 (4.11-4.16, 2) | -23.6% | 3.15 (3.15-3.15, 2) | -0.3% |
| strata_bench --clients 2 --long | 2 clients | total decode | tok/s | 64.92 (64.62-65.54, 3) | 37.19 (36.72-37.66, 2) | +74.6% | 62.66 (61.67-63.66, 2) | -3.5% |
| polystrata.py benchmark | short | decode | tok/s | 76.1 (60.8-81.8, 3) | 44.65 (43.7-45.6, 2) | +70.4% | not run | |
| polystrata.py benchmark | short | TTFT | s | 0.49 (0.49-0.5, 3) | 1.14 (1.11-1.17, 2) | -57.1% | not run | |
| polystrata.py benchmark | long-2000 | prefill | tok/s | 1035 (713.5-1037, 3) | 460.05 (455.9-464.2, 2) | +125.0% | not run | |
| polystrata.py benchmark | long-2000 | decode | tok/s | 72.1 (69.1-76.7, 3) | 64.3 (63.1-65.5, 2) | +12.1% | not run | |
| polystrata.py benchmark | long-8000 | prefill | tok/s | 1340.3 (873.9-1341.5, 3) | 772.8 (745.8-799.8, 2) | +73.4% | not run | |
| polystrata.py benchmark | long-8000 | decode | tok/s | 85.2 (82.7-92.8, 3) | 75.8 (74.9-76.7, 2) | +12.4% | not run | |
| run | load | model load | s | 102 (90-102, 3) | 73 (72-74, 2) | +39.7% | 129.5 (125-134, 2) | +27.0% |
| run | whole run | peak VRAM | MiB | 11438 (11438-11674, 3) | 11605 (11578-11632, 2) | -1.4% | 11458 (11438-11478, 2) | +0.2% |
| run | whole run | min MemAvailable | GB | 25.9 (25.1-26.3, 3) | 26 (25.9-26.1, 2) | -0.4% | 25.5 (25.1-25.9, 2) | -1.5% |
| run | whole run | max GPU temperature | C | 67 (66-68, 3) | 66 (65-67, 2) | +1.5% | 67.5 (67-68, 2) | +0.7% |
| load | benchmark load | experts in VRAM | of 10496 | 3647 (3647-3647, 3) | 3731 (3731-3731, 2) | -2.3% | 3647 (3647-3647, 2) | +0.0% |
| load | benchmark load | VRAM reserve | MiB | 960 (960-960, 3) | 383 (383-383, 2) | +150.7% | 960 (960-960, 2) | +0.0% |
| load | benchmark load | VRAM free after load | MiB | 1003 (995-1003, 3) | 347 (347-347, 2) | +189.0% | 1003 (1003-1003, 2) | +0.0% |
| load | before load | VRAM used (desktop) | MiB | 355 (355-653, 3) | 355 (355-355, 2) | +0.0% | 379.5 (355-404, 2) | +6.9% |
| load | before load | GPU temperature | C | 47 (34-48, 3) | 48.5 (48-49, 2) | -3.1% | 48.5 (48-49, 2) | +3.2% |

#### Standard models: report-template Results table (poly.13 loads)

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Gemma 4 26B-A4B UD-Q4_K_M, poly.13, N1, short chat | 48 (45-53) | 0 | 100 (100-100) | 9 | not measured | 81.5 (74.5-103.1) | 0.31 (0.30-0.36) |
| Gemma 4 26B-A4B UD-Q4_K_M, poly.13, N1, 4K prompt, fresh | 4101 (4101-4101) | 0 (0-0) | 24 (24-24) | 3 | 1443.6 (1436.0-1479.9) | not measured | 2.86 (2.83-2.96) |
| Gemma 4 26B-A4B UD-Q4_K_M, poly.13, N1, 16K prompt, fresh | 16390 (16390-16390) | 0 (0-0) | 24 (24-24) | 3 | 1689.1 (1684.5-1704.0) | not measured | 9.92 (9.65-10.15) |
| Gemma 4 26B-A4B UD-Q4_K_M, poly.13, N1, agent session, follow-up turns | 15315 (15311-15318) at the last turn | 12203 (12199-12206) at the last turn | up to 64 | 3 | 1175.8 (1052.7-1390.0) | 76.4 (65.1-86.3) | 2.70 (1.65-3.02) |
| Gemma 4 26B-A4B UD-Q4_K_M, poly.13, N2, short chat | 48 (45-53) | 0 | 100 (100-100) | 9 | not measured | 81.8 (74.8-102.4) | 0.30 (0.29-0.32) |
| Gemma 4 26B-A4B UD-Q4_K_M, poly.13, N2, 4K prompt, fresh | 4101 (4101-4101) | 0 (0-0) | 24 (24-24) | 3 | 1510.8 (1482.2-1546.3) | not measured | 2.78 (2.71-2.78) |
| Gemma 4 26B-A4B UD-Q4_K_M, poly.13, N2, 16K prompt, fresh | 16390 (16390-16390) | 0 (0-0) | 24 (24-24) | 3 | 1691.3 (1679.6-1704.6) | not measured | 9.86 (9.64-10.21) |
| Gemma 4 26B-A4B UD-Q4_K_M, poly.13, N2, agent session, follow-up turns | 15313 (15311-15321) at the last turn | 12201 (12199-12209) at the last turn | up to 64 | 3 | 1174.2 (937.3-1366.2) | 78.0 (61.5-97.7) | 2.84 (1.64-3.00) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N1, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 116.7 (87.9-137.1) | 0.27 (0.26-0.33) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N1, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1683.1 (1682.4-1784.4) | not measured | 2.40 (2.26-2.41) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N1, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 2121.7 (2038.3-2131.9) | not measured | 7.65 (7.57-7.91) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N1, agent session, follow-up turns | 14939 (14937-14942) at the last turn | 11945 (11943-11946) at the last turn | up to 64 | 3 | 1263.6 (991.0-1423.9) | 105.4 (93.8-119.2) | 2.53 (1.51-2.68) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N2, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 116.7 (96.7-148.8) | 0.27 (0.26-0.28) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N2, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1776.5 (1775.7-1779.7) | not measured | 2.28 (2.27-2.29) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N2, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 2127.8 (2117.4-2135.3) | not measured | 7.61 (7.55-7.63) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N2, agent session, follow-up turns | 14956 (14943-14957) at the last turn | 11954 (11941-11957) at the last turn | up to 64 | 3 | 1270.2 (1077.7-1452.7) | 110.4 (90.0-121.1) | 2.45 (1.51-2.62) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N3, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 118.3 (92.4-145.9) | 0.27 (0.25-0.28) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N3, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1801.3 (1785.7-1806.9) | not measured | 2.25 (2.25-2.27) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N3, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 2145.5 (2136.4-2146.4) | not measured | 7.53 (7.51-7.54) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N3, agent session, follow-up turns | 14952 (14937-14956) at the last turn | 11955 (11938-11957) at the last turn | up to 64 | 3 | 1267.6 (987.8-1488.3) | 107.9 (90.9-116.7) | 2.41 (1.51-2.65) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N4, short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 114.5 (97.3-149.1) | 0.27 (0.25-0.27) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N4, 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 (24-24) | 3 | 1801.3 (1683.5-1806.3) | not measured | 2.25 (2.25-2.40) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N4, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 2137.0 (2027.6-2149.1) | not measured | 7.54 (7.50-7.97) |
| Qwen3.6-35B-A3B UD-Q3_K_M, poly.13, N4, agent session, follow-up turns | 14950 (14942-14956) at the last turn | 11948 (11944-11959) at the last turn | up to 64 | 3 | 1266.3 (1111.4-1463.9) | 104.8 (87.7-116.4) | 2.44 (1.50-2.62) |
| Tiel-Coder-35B-A3B UD-Q3_K_XL, poly.13, N1, short chat | 224 (221-229) | 0 | 100 (100-100) | 9 | not measured | 98.1 (76.8-123.3) | 0.43 (0.42-0.47) |
| Tiel-Coder-35B-A3B UD-Q3_K_XL, poly.13, N1, 4K prompt, fresh | 4025 (4025-4025) | 0 (0-0) | 24 (24-24) | 3 | 1716.0 (1597.3-1744.2) | not measured | 2.37 (2.33-2.54) |
| Tiel-Coder-35B-A3B UD-Q3_K_XL, poly.13, N1, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 2068.9 (2033.3-2085.5) | not measured | 7.86 (7.72-7.92) |
| Tiel-Coder-35B-A3B UD-Q3_K_XL, poly.13, N1, agent session, follow-up turns | 15213 (15209-15228) at the last turn | 12263 (12259-12278) at the last turn | up to 64 | 3 | 1236.6 (1113.0-1418.8) | 93.6 (77.2-110.1) | 2.36 (1.44-2.98) |
| Tiel-Coder-35B-A3B UD-Q3_K_XL, poly.13, N2, short chat | 224 (221-229) | 0 | 100 (100-100) | 9 | not measured | 101.5 (83.9-118.8) | 0.43 (0.42-0.44) |
| Tiel-Coder-35B-A3B UD-Q3_K_XL, poly.13, N2, 4K prompt, fresh | 4025 (4025-4025) | 0 (0-0) | 24 (24-24) | 3 | 1744.9 (1735.7-1763.0) | not measured | 2.31 (2.30-2.34) |
| Tiel-Coder-35B-A3B UD-Q3_K_XL, poly.13, N2, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 2070.2 (2065.9-2073.6) | not measured | 7.80 (7.78-7.84) |
| Tiel-Coder-35B-A3B UD-Q3_K_XL, poly.13, N2, agent session, follow-up turns | 15209 (15201-15216) at the last turn | 12259 (12251-12266) at the last turn | up to 64 | 3 | 1249.7 (1140.7-1437.7) | 93.6 (83.2-109.0) | 2.38 (1.39-2.76) |

#### Standard models: poly.12 against poly.13, per load and medians

| Model | Metric | poly.12 per load | poly.13 per load | poly.12 median | poly.13 median | Change |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Gemma 4 26B-A4B UD-Q4_K_M | strata_bench chat decode (tok/s) | 83.5 | 81.5 / 81.8 | 83.5 | 81.7 | -2.2% |
| Gemma 4 26B-A4B UD-Q4_K_M | strata_bench 4K prompt (tok/s) | 1,544.9 | 1,443.6 / 1,510.8 | 1,544.9 | 1,477.2 | -4.4% |
| Gemma 4 26B-A4B UD-Q4_K_M | strata_bench 16K prompt (tok/s) | 1,698.2 | 1,689.1 / 1,691.3 | 1,698.2 | 1,690.2 | -0.5% |
| Gemma 4 26B-A4B UD-Q4_K_M | strata_bench agent decode (tok/s) | 75.8 | 76.4 / 78.0 | 75.8 | 77.2 | +1.8% |
| Gemma 4 26B-A4B UD-Q4_K_M | strata_bench 2-client total (tok/s) | 62.4 | 64.9 / 64.4 | 62.4 | 64.6 | +3.6% |
| Gemma 4 26B-A4B UD-Q4_K_M | polystrata.py short decode (tok/s) | 100.5 | 88.8 / 100.1 | 100.5 | 94.4 | -6.0% |
| Gemma 4 26B-A4B UD-Q4_K_M | polystrata.py short TTFT (s) | 0.70 | 0.60 / 0.52 | 0.70 | 0.56 | -20.6% |
| Gemma 4 26B-A4B UD-Q4_K_M | polystrata.py ~3K prefill (tok/s) | 1,404.3 | 1,394.2 / 1,386.0 | 1,404.3 | 1,390.1 | -1.0% |
| Gemma 4 26B-A4B UD-Q4_K_M | polystrata.py ~3K decode (tok/s) | 93.7 | 73.8 / 87.3 | 93.7 | 80.5 | -14.0% |
| Gemma 4 26B-A4B UD-Q4_K_M | polystrata.py ~10K prefill (tok/s) | 1,531.4 | 1,538.3 / 1,538.2 | 1,531.4 | 1,538.2 | +0.4% |
| Gemma 4 26B-A4B UD-Q4_K_M | polystrata.py ~10K decode (tok/s) | 79.4 | 70.9 / 80.4 | 79.4 | 75.7 | -4.7% |
| Qwen3.6-35B-A3B UD-Q3_K_M | strata_bench chat decode (tok/s) | 114.6 / 114.2 / 119.1 | 116.7 / 116.7 / 118.3 / 114.5 | 114.6 | 116.7 | +1.8% |
| Qwen3.6-35B-A3B UD-Q3_K_M | strata_bench 4K prompt (tok/s) | 1,793.2 / 1,795.7 / 1,793.7 | 1,683.1 / 1,776.5 / 1,801.3 / 1,801.3 | 1,793.7 | 1,788.9 | -0.3% |
| Qwen3.6-35B-A3B UD-Q3_K_M | strata_bench 16K prompt (tok/s) | 2,062.4 / 2,064.8 / 2,064.1 | 2,121.7 / 2,127.8 / 2,145.5 / 2,137.0 | 2,064.1 | 2,132.4 | +3.3% |
| Qwen3.6-35B-A3B UD-Q3_K_M | strata_bench agent decode (tok/s) | 102.5 / 100.8 / 103.1 | 105.4 / 110.4 / 107.9 / 104.8 | 102.5 | 106.7 | +4.0% |
| Qwen3.6-35B-A3B UD-Q3_K_M | strata_bench 2-client total (tok/s) | 83.4 / 86.4 / 86.1 | 89.0 / 85.8 / 88.0 / 87.5 | 86.1 | 87.7 | +1.8% |
| Qwen3.6-35B-A3B UD-Q3_K_M | polystrata.py short decode (tok/s) | 121.3 / 122.1 / 120.0 | 112.6 / 125.3 / 119.8 / 124.1 | 121.3 | 121.9 | +0.5% |
| Qwen3.6-35B-A3B UD-Q3_K_M | polystrata.py short TTFT (s) | 0.42 / 0.42 / 0.37 | 0.48 / 0.39 / 0.38 / 0.42 | 0.42 | 0.41 | -3.6% |
| Qwen3.6-35B-A3B UD-Q3_K_M | polystrata.py ~3K prefill (tok/s) | 1,459.1 / 1,459.1 / 1,457.8 | 1,510.9 / 1,466.9 / 1,465.7 / 1,467.3 | 1,459.1 | 1,467.1 | +0.5% |
| Qwen3.6-35B-A3B UD-Q3_K_M | polystrata.py ~3K decode (tok/s) | 115.4 / 114.3 / 112.9 | 115.3 / 120.1 / 117.2 / 121.7 | 114.3 | 118.7 | +3.8% |
| Qwen3.6-35B-A3B UD-Q3_K_M | polystrata.py ~10K prefill (tok/s) | 1,628.9 / 1,627.7 / 1,616.6 | 1,653.0 / 1,658.1 / 1,661.2 / 1,650.5 | 1,627.7 | 1,655.5 | +1.7% |
| Qwen3.6-35B-A3B UD-Q3_K_M | polystrata.py ~10K decode (tok/s) | 122.0 / 121.4 / 117.0 | 121.7 / 119.8 / 120.6 / 122.6 | 121.4 | 121.2 | -0.2% |
| Tiel-Coder-35B-A3B UD-Q3_K_XL | strata_bench chat decode (tok/s) | 96.6 | 98.1 / 101.5 | 96.6 | 99.8 | +3.3% |
| Tiel-Coder-35B-A3B UD-Q3_K_XL | strata_bench 4K prompt (tok/s) | 1,736.0 | 1,716.0 / 1,744.9 | 1,736.0 | 1,730.5 | -0.3% |
| Tiel-Coder-35B-A3B UD-Q3_K_XL | strata_bench 16K prompt (tok/s) | 2,009.9 | 2,068.9 / 2,070.2 | 2,009.9 | 2,069.6 | +3.0% |
| Tiel-Coder-35B-A3B UD-Q3_K_XL | strata_bench agent decode (tok/s) | 95.8 | 93.6 / 93.6 | 95.8 | 93.6 | -2.3% |
| Tiel-Coder-35B-A3B UD-Q3_K_XL | strata_bench 2-client total (tok/s) | 67.4 | 69.8 / 71.1 | 67.4 | 70.5 | +4.5% |
| Tiel-Coder-35B-A3B UD-Q3_K_XL | polystrata.py short decode (tok/s) | 98.2 | 89.9 / 109.7 | 98.2 | 99.8 | +1.6% |
| Tiel-Coder-35B-A3B UD-Q3_K_XL | polystrata.py short TTFT (s) | 0.66 | 0.75 / 0.62 | 0.66 | 0.69 | +3.9% |
| Tiel-Coder-35B-A3B UD-Q3_K_XL | polystrata.py ~3K prefill (tok/s) | 1,397.8 | 1,145.0 / 1,430.6 | 1,397.8 | 1,287.8 | -7.9% |
| Tiel-Coder-35B-A3B UD-Q3_K_XL | polystrata.py ~3K decode (tok/s) | 101.5 | 90.1 / 104.2 | 101.5 | 97.2 | -4.3% |
| Tiel-Coder-35B-A3B UD-Q3_K_XL | polystrata.py ~10K prefill (tok/s) | 1,620.4 | 1,353.9 / 1,523.6 | 1,620.4 | 1,438.8 | -11.2% |
| Tiel-Coder-35B-A3B UD-Q3_K_XL | polystrata.py ~10K decode (tok/s) | 106.4 | 98.1 / 108.9 | 106.4 | 103.5 | -2.7% |

#### Standard models: every metric (STD-COMPARE.csv, recomputed)

| Model | Tool | Case | Metric | Unit | poly.13 median (range, n) | poly.12 median (range, n) | Change |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| gemma4-ud-q4_k_m | strata_bench --clients 2 --long | chat | decode median | tok/s | 81.65 (81.5-81.8, 2) | 83.5 (83.5-83.5, 1) | -2.2% |
| gemma4-ud-q4_k_m | strata_bench --clients 2 --long | chat | first token median | s | 0.3 (0.3-0.31, 2) | 0.35 (0.35-0.35, 1) | -12.9% |
| gemma4-ud-q4_k_m | strata_bench --clients 2 --long | prompt-4k | prompt | tok/s | 1477.2 (1443.6-1510.8, 2) | 1544.9 (1544.9-1544.9, 1) | -4.4% |
| gemma4-ud-q4_k_m | strata_bench --clients 2 --long | prompt-4k | first token | s | 2.82 (2.78-2.86, 2) | 2.73 (2.73-2.73, 1) | +3.3% |
| gemma4-ud-q4_k_m | strata_bench --clients 2 --long | prompt-16k | prompt | tok/s | 1690.2 (1689.1-1691.3, 2) | 1698.2 (1698.2-1698.2, 1) | -0.5% |
| gemma4-ud-q4_k_m | strata_bench --clients 2 --long | prompt-16k | first token | s | 9.89 (9.86-9.92, 2) | 9.74 (9.74-9.74, 1) | +1.5% |
| gemma4-ud-q4_k_m | strata_bench --clients 2 --long | agent | decode | tok/s | 77.2 (76.4-78, 2) | 75.8 (75.8-75.8, 1) | +1.8% |
| gemma4-ud-q4_k_m | strata_bench --clients 2 --long | agent | conversation cache hit | % | 68.03 (68.03-68.03, 2) | 68.03 (68.03-68.03, 1) | +0.0% |
| gemma4-ud-q4_k_m | strata_bench --clients 2 --long | agent | turn first token | s | 2.77 (2.7-2.84, 2) | 2.73 (2.73-2.73, 1) | +1.5% |
| gemma4-ud-q4_k_m | strata_bench --clients 2 --long | 2 clients | total decode | tok/s | 64.65 (64.36-64.93, 2) | 62.37 (62.37-62.37, 1) | +3.6% |
| gemma4-ud-q4_k_m | polystrata.py benchmark | short | decode | tok/s | 94.45 (88.8-100.1, 2) | 100.5 (100.5-100.5, 1) | -6.0% |
| gemma4-ud-q4_k_m | polystrata.py benchmark | short | TTFT | s | 0.56 (0.52-0.6, 2) | 0.7 (0.7-0.7, 1) | -20.6% |
| gemma4-ud-q4_k_m | polystrata.py benchmark | long-2000 | prefill | tok/s | 1390.1 (1386-1394.2, 2) | 1404.3 (1404.3-1404.3, 1) | -1.0% |
| gemma4-ud-q4_k_m | polystrata.py benchmark | long-2000 | decode | tok/s | 80.55 (73.8-87.3, 2) | 93.7 (93.7-93.7, 1) | -14.0% |
| gemma4-ud-q4_k_m | polystrata.py benchmark | long-8000 | prefill | tok/s | 1538.25 (1538.2-1538.3, 2) | 1531.4 (1531.4-1531.4, 1) | +0.4% |
| gemma4-ud-q4_k_m | polystrata.py benchmark | long-8000 | decode | tok/s | 75.65 (70.9-80.4, 2) | 79.4 (79.4-79.4, 1) | -4.7% |
| gemma4-ud-q4_k_m | run | load | model load | s | 54 (36-72, 2) | 10 (10-10, 1) | +440.0% |
| gemma4-ud-q4_k_m | run | whole run | peak VRAM | MiB | 11619 (11619-11619, 2) | 11619 (11619-11619, 1) | +0.0% |
| gemma4-ud-q4_k_m | run | whole run | min MemAvailable | GB | 42.15 (42.1-42.2, 2) | 41.7 (41.7-41.7, 1) | +1.1% |
| gemma4-ud-q4_k_m | run | whole run | max GPU temperature | C | 69 (68-70, 2) | 68 (68-68, 1) | +1.5% |
| gemma4-ud-q4_k_m | load | benchmark load | experts in VRAM | of 3840 | 1952 (1952-1952, 2) | 1913 (1913-1913, 1) | +2.0% |
| gemma4-ud-q4_k_m | load | benchmark load | VRAM reserve | MiB | 383 (383-383, 2) | 383 (383-383, 1) | +0.0% |
| gemma4-ud-q4_k_m | load | benchmark load | VRAM free after load | MiB | 434 (434-434, 2) | 354 (354-354, 1) | +22.6% |
| gemma4-ud-q4_k_m | load | before load | VRAM used (desktop) | MiB | 394 (394-394, 2) | 394 (394-394, 1) | +0.0% |
| gemma4-ud-q4_k_m | load | before load | GPU temperature | C | 41 (33-49, 2) | 49 (49-49, 1) | -16.3% |
| qwen36-ud-q3_k_m | strata_bench --clients 2 --long | chat | decode median | tok/s | 116.7 (114.5-118.3, 4) | 114.6 (114.2-119.1, 3) | +1.8% |
| qwen36-ud-q3_k_m | strata_bench --clients 2 --long | chat | first token median | s | 0.27 (0.27-0.27, 4) | 0.29 (0.29-0.29, 3) | -6.9% |
| qwen36-ud-q3_k_m | strata_bench --clients 2 --long | prompt-4k | prompt | tok/s | 1788.9 (1683.1-1801.3, 4) | 1793.7 (1793.2-1795.7, 3) | -0.3% |
| qwen36-ud-q3_k_m | strata_bench --clients 2 --long | prompt-4k | first token | s | 2.26 (2.25-2.4, 4) | 2.27 (2.27-2.28, 3) | -0.2% |
| qwen36-ud-q3_k_m | strata_bench --clients 2 --long | prompt-16k | prompt | tok/s | 2132.4 (2121.7-2145.5, 4) | 2064.1 (2062.4-2064.8, 3) | +3.3% |
| qwen36-ud-q3_k_m | strata_bench --clients 2 --long | prompt-16k | first token | s | 7.58 (7.53-7.65, 4) | 7.81 (7.8-7.81, 3) | -3.0% |
| qwen36-ud-q3_k_m | strata_bench --clients 2 --long | agent | decode | tok/s | 106.65 (104.8-110.4, 4) | 102.5 (100.8-103.1, 3) | +4.0% |
| qwen36-ud-q3_k_m | strata_bench --clients 2 --long | agent | conversation cache hit | % | 68.69 (68.69-68.7, 4) | 68.7 (68.7-68.7, 3) | -0.0% |
| qwen36-ud-q3_k_m | strata_bench --clients 2 --long | agent | turn first token | s | 2.45 (2.41-2.53, 4) | 2.55 (2.54-2.56, 3) | -4.1% |
| qwen36-ud-q3_k_m | strata_bench --clients 2 --long | 2 clients | total decode | tok/s | 87.7 (85.75-88.98, 4) | 86.12 (83.43-86.42, 3) | +1.8% |
| qwen36-ud-q3_k_m | polystrata.py benchmark | short | decode | tok/s | 121.95 (112.6-125.3, 4) | 121.3 (120-122.1, 3) | +0.5% |
| qwen36-ud-q3_k_m | polystrata.py benchmark | short | TTFT | s | 0.41 (0.38-0.48, 4) | 0.42 (0.37-0.42, 3) | -3.6% |
| qwen36-ud-q3_k_m | polystrata.py benchmark | long-2000 | prefill | tok/s | 1467.1 (1465.7-1510.9, 4) | 1459.1 (1457.8-1459.1, 3) | +0.5% |
| qwen36-ud-q3_k_m | polystrata.py benchmark | long-2000 | decode | tok/s | 118.65 (115.3-121.7, 4) | 114.3 (112.9-115.4, 3) | +3.8% |
| qwen36-ud-q3_k_m | polystrata.py benchmark | long-8000 | prefill | tok/s | 1655.55 (1650.5-1661.2, 4) | 1627.7 (1616.6-1628.9, 3) | +1.7% |
| qwen36-ud-q3_k_m | polystrata.py benchmark | long-8000 | decode | tok/s | 121.15 (119.8-122.6, 4) | 121.4 (117-122, 3) | -0.2% |
| qwen36-ud-q3_k_m | run | load | model load | s | 37 (37-100, 4) | 8 (8-9, 3) | +362.5% |
| qwen36-ud-q3_k_m | run | whole run | peak VRAM | MiB | 11617 (11616-11621, 4) | 11612 (11612-11612, 3) | +0.0% |
| qwen36-ud-q3_k_m | run | whole run | min MemAvailable | GB | 45.4 (45.1-45.5, 4) | 45.5 (45.3-45.5, 3) | -0.2% |
| qwen36-ud-q3_k_m | run | whole run | max GPU temperature | C | 66 (66-67, 4) | 67 (67-67, 3) | -1.5% |
| qwen36-ud-q3_k_m | load | benchmark load | experts in VRAM | of 10496 | 6141 (6141-6141, 4) | 5940 (5940-5940, 3) | +3.4% |
| qwen36-ud-q3_k_m | load | benchmark load | VRAM reserve | MiB | 383 (383-383, 4) | 383 (383-383, 3) | +0.0% |
| qwen36-ud-q3_k_m | load | benchmark load | VRAM free after load | MiB | 434 (434-434, 4) | 354 (354-354, 3) | +22.6% |
| qwen36-ud-q3_k_m | load | before load | VRAM used (desktop) | MiB | 391 (391-394, 4) | 391 (391-391, 3) | +0.0% |
| qwen36-ud-q3_k_m | load | before load | GPU temperature | C | 48 (48-48, 4) | 48 (48-48, 3) | +0.0% |
| tiel-ud-q3_k_xl | strata_bench --clients 2 --long | chat | decode median | tok/s | 99.8 (98.1-101.5, 2) | 96.6 (96.6-96.6, 1) | +3.3% |
| tiel-ud-q3_k_xl | strata_bench --clients 2 --long | chat | first token median | s | 0.43 (0.43-0.43, 2) | 0.51 (0.51-0.51, 1) | -15.7% |
| tiel-ud-q3_k_xl | strata_bench --clients 2 --long | prompt-4k | prompt | tok/s | 1730.45 (1716-1744.9, 2) | 1736 (1736-1736, 1) | -0.3% |
| tiel-ud-q3_k_xl | strata_bench --clients 2 --long | prompt-4k | first token | s | 2.34 (2.31-2.37, 2) | 2.35 (2.35-2.35, 1) | -0.4% |
| tiel-ud-q3_k_xl | strata_bench --clients 2 --long | prompt-16k | prompt | tok/s | 2069.55 (2068.9-2070.2, 2) | 2009.9 (2009.9-2009.9, 1) | +3.0% |
| tiel-ud-q3_k_xl | strata_bench --clients 2 --long | prompt-16k | first token | s | 7.83 (7.8-7.86, 2) | 8.03 (8.03-8.03, 1) | -2.5% |
| tiel-ud-q3_k_xl | strata_bench --clients 2 --long | agent | decode | tok/s | 93.6 (93.6-93.6, 2) | 95.8 (95.8-95.8, 1) | -2.3% |
| tiel-ud-q3_k_xl | strata_bench --clients 2 --long | agent | conversation cache hit | % | 69.96 (69.96-69.96, 2) | 69.95 (69.95-69.95, 1) | +0.0% |
| tiel-ud-q3_k_xl | strata_bench --clients 2 --long | agent | turn first token | s | 2.37 (2.36-2.38, 2) | 2.43 (2.43-2.43, 1) | -2.5% |
| tiel-ud-q3_k_xl | strata_bench --clients 2 --long | 2 clients | total decode | tok/s | 70.47 (69.84-71.09, 2) | 67.43 (67.43-67.43, 1) | +4.5% |
| tiel-ud-q3_k_xl | polystrata.py benchmark | short | decode | tok/s | 99.8 (89.9-109.7, 2) | 98.2 (98.2-98.2, 1) | +1.6% |
| tiel-ud-q3_k_xl | polystrata.py benchmark | short | TTFT | s | 0.69 (0.62-0.75, 2) | 0.66 (0.66-0.66, 1) | +3.9% |
| tiel-ud-q3_k_xl | polystrata.py benchmark | long-2000 | prefill | tok/s | 1287.8 (1145-1430.6, 2) | 1397.8 (1397.8-1397.8, 1) | -7.9% |
| tiel-ud-q3_k_xl | polystrata.py benchmark | long-2000 | decode | tok/s | 97.15 (90.1-104.2, 2) | 101.5 (101.5-101.5, 1) | -4.3% |
| tiel-ud-q3_k_xl | polystrata.py benchmark | long-8000 | prefill | tok/s | 1438.75 (1353.9-1523.6, 2) | 1620.4 (1620.4-1620.4, 1) | -11.2% |
| tiel-ud-q3_k_xl | polystrata.py benchmark | long-8000 | decode | tok/s | 103.5 (98.1-108.9, 2) | 106.4 (106.4-106.4, 1) | -2.7% |
| tiel-ud-q3_k_xl | run | load | model load | s | 65 (37-93, 2) | 9 (9-9, 1) | +622.2% |
| tiel-ud-q3_k_xl | run | whole run | peak VRAM | MiB | 11598.5 (11579-11618, 2) | 11627 (11627-11627, 1) | -0.2% |
| tiel-ud-q3_k_xl | run | whole run | min MemAvailable | GB | 45.35 (44.9-45.8, 2) | 45.2 (45.2-45.2, 1) | +0.3% |
| tiel-ud-q3_k_xl | run | whole run | max GPU temperature | C | 67.5 (67-68, 2) | 67 (67-67, 1) | +0.7% |
| tiel-ud-q3_k_xl | load | benchmark load | experts in VRAM | of 10496 | 6141 (6141-6141, 2) | 5941 (5941-5941, 1) | +3.4% |
| tiel-ud-q3_k_xl | load | benchmark load | VRAM reserve | MiB | 383 (383-383, 2) | 383 (383-383, 1) | +0.0% |
| tiel-ud-q3_k_xl | load | benchmark load | VRAM free after load | MiB | 433 (432-434, 2) | 354 (354-354, 1) | +22.3% |
| tiel-ud-q3_k_xl | load | before load | VRAM used (desktop) | MiB | 371.5 (352-391, 2) | 352 (352-352, 1) | +5.5% |
| tiel-ud-q3_k_xl | load | before load | GPU temperature | C | 48 (48-48, 2) | 49 (49-49, 1) | -2.0% |
