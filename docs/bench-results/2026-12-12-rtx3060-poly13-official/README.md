# Community benchmark on NVIDIA RTX 3060 12 GB: poly.13 at setup defaults

Measured on 2026-12-12 (CST). Four models on PolyStrata **v0.2.20-poly.13** (`7c055a76`) with the ready-made
Windows CUDA engine `strata-poly` 0.1.66. **Every config was written by poly.13's own `setup.py` with its defaults for this PC, and
nothing was edited by hand** (the three non-Qwen4 models were set up with `--vision no`, see below). poly.12 was installed beside it
and measured the same morning, on the same models, for a same-day comparison. The method is the one of the earlier poly.11 and poly.12
runs on this card. Main limitation: one card, speed only, few loads per config, and only 4 of the 10 standard models
(see [Models not run](#models-not-run)).

**Read this first:** on Qwen4 poly.13 is much faster than poly.12 here (4K prefill +32%, 16K +35%, 2-client total +75%), but the
two versions did not run with the same VRAM headroom. poly.13's `setup.py` now writes `--vram-reserve-mib 960` for Qwen4, so
**poly.13 ran with about 1,003 MiB of VRAM free after load, poly.12 with 347 MiB** (its engine default of 383 MiB reserve). poly.12 also
had only 2 loads, with a wide spread at 4K (833 and 1,023). The older-shard arm shows that the new Qwen4 weights are not the cause.
On the three other models, where both versions wrote **identical engine arguments**, poly.13 is within about 5% of poly.12. **So much
of Qwen4's +32–75% likely comes from poly.13's new 960 MiB VRAM reserve, not from kernels.** One earlier result on this PC points the
other way (see [What the Qwen4 gain is and is not](#what-the-qwen4-gain-is-and-is-not)), and this run does not settle it.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3060 12 GB (12,288 MiB), driver 591.59 (CUDA 13.1), PCIe 3.0 x16 (the card supports 4.0, the board 3.0),
  stock power limit 170 W. It also drives the Windows desktop.
- CPU: Intel Xeon W-2145 (8 cores, 16 threads). RAM: 64 GB. Storage: NVMe SSD.
- OS: Windows 11 Pro for Workstations, build 10.0.26300. No driver or OS change was made for this run.
- PolyStrata v0.2.20-poly.13, tag commit `7c055a76967ea96006c82a996472f66daf0cad96`: the tag's source, with a Python 3.12.10 venv.
- Engine: release asset `strata-poly-windows-x64-3a6089fcbb7c60ba.zip` (115,289,357 bytes, SHA-256 `26c322c8…be41`), equal to the GitHub
  asset digest and the release notes, installed by `setup.py` from a local copy of that file. The installed `engine-poly/` is identical
  to the asset, and the PE import check finds 0 missing DLLs (`qwen4-ud-q4_k_xl/journal/pkgcheck.txt`). `BUILD.json`: engine 0.1.66,
  source `71eddb27e6111acd`, CUDA 13.0, archs 75/80/86/89/120. CUDA runtime from pip: cuBLAS 13.0.2.14, cudart 13.0.96.
- `tools/strata_bench.py`, `tools/needle_bench.py` and `polystrata.py` are byte-identical in poly.12 and poly.13
  (`qwen4-ud-q4_k_xl/journal/diff-terminal.txt`).
- Comparison build: v0.2.20-poly.12 (`461eeedf`, engine 0.1.66, source `12b1aa6eb62bc3af`), installed on this PC on 2026-12-06, with
  configs written by poly.12's own `setup.py`.
- Background: the desktop session was idle for the whole run (no keyboard or mouse input, logged every 10 s). Steam, Meta Horizon and
  Edge were closed before the run. Nothing else used the GPU (checked before every load). Desktop VRAM before each load was
  337–404 MiB, except the first Qwen4 load (653 MiB, right after the apps were closed). Two Prometheus exporters kept running.

## Model and configuration

| Model | File(s) | Engine arguments (poly.13 = poly.12 unless noted) |
| --- | --- | --- |
| Qwen4-35B-A3B UD-Q4_K_XL | shard 1 `df7f699d…` (the 2026-12-07 update, [#620](https://github.com/simplexai-labs/PolyStrata/pull/620)), shard 2 `419b9385…` | `--max-context 32768 --conversation-cache-mib auto`; **poly.13 adds `--vram-reserve-mib 960`**; poly.13 starts from the bundled `qwen4exp-40x256.prof` |
| Gemma 4 26B-A4B UD-Q4_K_M | `f2c28b3d…`, draft model `mtp-gemma-4-26B-A4B-it-Q8_0.gguf` `6326fb9f…` | `--max-context 32768 --draft-model … --conversation-cache-mib auto` |
| Qwen3.6-35B-A3B UD-Q3_K_M | `8966dd0c…` (draft block in the file) | `--max-context 32768 --conversation-cache-mib auto --tail-skip 6` |
| Tiel-Coder-35B-A3B UD-Q3_K_XL | `46b8fbeb…` (draft block in the file) | `--max-context 32768 --conversation-cache-mib auto` |

- `setup.py --family <f> [--model <size>] --yes --no-start --data-dir <data-dir> --host 127.0.0.1 --port 8099`, once per version and
  model. Qwen4 took `setup.py`'s recommendations (UD-Q4_K_XL, 32K, embedded MTP, images off). Each config and `setup.py`'s console
  are in `<model>/<load>/setup/` and `qwen4-ud-q4_k_xl/journal/setup-console.txt`, `run-std/stdsetup*.log`.
- **Images:** on NVIDIA, `setup.py` turns images on by default for Gemma 4, Qwen3.6 and Tiel (with the CPU image encoder on a card
  under 24 GB), which would have downloaded an image encoder. No downloads were allowed for this run, so these three were set up with
  `--vision no`, the only choice not left to `setup.py`. The CPU encoder takes no VRAM. Qwen4's default is images off.
- Every model file was checked against poly.13's SHA-256 pins: Qwen4 shard 1 was downloaded for this run at poly.13's pinned
  revision; the other files were already on the PC and were not downloaded again.
- No opt-in flag is in any config: no `--dmtp`, `--batch`, NVFP4 KV, `WIDE_MMA` or MXFP8 (checked by the run script), and no `STRATA_*`
  variable was set.
- **UNOFFICIAL older-shard arm (Qwen4 only):** poly.13's Qwen4 config with only `--model` changed to the shard 1 from before #620
  (`c70ce391…`, the file the poly.11 and poly.12 runs used). It separates the engine from the weights and is reported only beside
  the official loads.

### Models not run

Six of the ten standard models of [#452](https://github.com/simplexai-labs/PolyStrata/pull/452) were **not run on this card**:
Qwen3.6-35B-A3B UD-Q4_K_M, Gemma 4 26B-A4B UD-Q3_K_M and QAT-UD-Q4_K_XL, Groot 19B-A3B Q4_K_M, Ornith 1.5 35B-A3B APEX-I-Compact and
Inkling 2 Mini UD-Q4_K_XL. Their files are not on this PC, and no downloads were made for this run (disk space). There are no
poly.13 numbers for them here.

## Method

- **Fresh server start for every load** (`serve/server.py --engine strata --config <config> --port 8099`, bound to 127.0.0.1), then a
  card check (one chat at temperature 0, thinking off, must answer "ready").
- **B: `tools/strata_bench.py --clients 2 --long`** on every load (3 runs per case; it skips its 32K step at a 32K context, turns
  thinking off and uses temperature 0). **This is the like-for-like comparison: it runs first on every load.**
- **Needle:** `needle_bench.py` at 32K (depths 10/50/90) and the ladder 8K/16K/32K × 10/50/90, on the first poly.13 load of each model
  (and on the first older-shard load).
- **A: `polystrata.py benchmark --model <name> --port 8099`** at its defaults (a short prompt and about 3K and 10K tokens, 256 output
  tokens, no thinking setting), on every poly.13 and poly.12 load (not on the older-shard loads, because it would load the official
  config).
- **Load order.** Qwen4: N1 O1 P1 N2 O2 P2 N3 (N = poly.13 official, P = poly.12 official, O = UNOFFICIAL older shard). Each
  other model: N1 P1 N2, and if any strata_bench metric of P1 differed from the poly.13 loads by more than 5%, two more pairs
  P2 N3 P3 N4 (only Qwen3.6 crossed it: agent decode +5.3%).
- **Expert profiles.** Qwen4 loads start from fixed snapshots: poly.13 from the profile `setup.py` seeded from the bundled
  `qwen4exp-40x256.prof`, poly.12 from the profile of its earlier runs on this PC. The other models start every load with no profile.
- After each tool the run script counted the engine's "engine started" lines: exactly 1 per load on every load (`engine-starts.csv`).
- Stop rules (none fired): crash, OOM or CUDA error, wrong card-check answer, free RAM under 4 GiB, GPU over 85 °C for 60 s, console
  input; a 10-minute limit per tool as a safety stop (never reached).

## Results

### Qwen4-35B-A3B UD-Q4_K_XL

B (`strata_bench.py`) on the three official poly.13 loads, from `qwen4-ud-q4_k_xl/<load>/A/<dated>/results.json`:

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

Medians and ranges over the requests that returned a token. The 32K row is not measured: the tool skips it at a 32K context. The
agent row covers turns 1 to 5 of 3 sessions; its prompt speed counts only the tokens read fresh. [`tables.py`](tables.py) writes this
table from the per-request data and checks it against the table `strata_bench.py` wrote into each `README.md` beside `results.json`.

#### poly.12 against poly.13, same morning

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

| Per load | N1 | O1 | P1 | N2 | O2 | P2 | N3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Experts in VRAM, of 10,496 | 3,647 | 3,647 | 3,731 | 3,647 | 3,647 | 3,731 | 3,647 |
| VRAM reserve, MiB | 960 | 960 | 383 | 960 | 960 | 383 | 960 |
| VRAM free after load, MiB | 995 | 1,003 | 347 | 1,003 | 1,003 | 347 | 1,003 |
| Desktop VRAM before load, MiB | 653 | 404 | 355 | 355 | 355 | 355 | 355 |
| Peak card VRAM during the run, MiB | 11,674 | 11,478 | 11,578 | 11,438 | 11,438 | 11,632 | 11,438 |
| Model load, s | 90 | 125 | 72 | 102 | 134 | 74 | 102 |

| Load | needle 32K, depths 10/50/90 | ladder 8K/16K/32K x 10/50/90 |
| --- | ---: | ---: |
| N1 | 3/3 | 9/9 |
| O1 | 3/3 | 9/9 |

### What the Qwen4 gain is and is not

- **Not the weights.** The older shard 1 on poly.13 (O1, O2) is within 5% of the pinned file on every strata_bench metric.
- **Not explained by the same engine at the same settings.** poly.13 ran with its new default `--vram-reserve-mib 960`; poly.12 kept
  its engine default (383 MiB). After load poly.13 had about 1,003 MiB of VRAM free and 3,647 experts in VRAM; poly.12 had 347 MiB
  free and 3,731 experts. On a card that also drives the Windows desktop, that headroom can matter. Because the three other models,
  with identical arguments on both versions, are within about 5%, **much of the Qwen4 gain likely comes from the new reserve, not
  from kernels.**
- **One result points the other way:** on this PC on 2026-12-07, poly.12 with `--vram-reserve-mib 1024` was about 20% *slower* at 4K than poly.12 at its
  default (3 loads each). poly.13 also changes Qwen4 itself: the bundled hotness profile it starts from, the deferred-rank injection
  fix (#615) and new prefill kernels. This run does not separate these causes; poly.13 with the reserve set to 383 MiB, or poly.12 with
  960 MiB from the same profile, would.
- poly.12 had only 2 loads here, and its 4K prefill spread is wide (833 and 1,023); poly.13's 3 loads are close (1,221–1,224).
- **The three other models** (below) ran with identical engine arguments and the same 383 MiB reserve on both versions, and poly.13 is
  within about 5% of poly.12 on all of them.

### Gemma 4, Qwen3.6 and Tiel

B (`strata_bench.py`) on the poly.13 loads:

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

#### poly.12 against poly.13, same morning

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

- **No slowdown on poly.13 in strata_bench**: every metric is within 5% (Qwen3.6, the only one to cross 5% in its first pair, has
  4 poly.13 and 3 poly.12 loads). poly.13 placed slightly more experts in VRAM than poly.12 from the same empty start
  (Gemma 1,952 vs 1,913 of 3,840; Qwen3.6 and Tiel 6,141 vs 5,940 of 10,496) with the same reserve (`STD-loads.csv`).
- **polystrata.py benchmark: read it per load.** On the first poly.13 load of each model it runs after the needle tests, and it is
  slower there on every model (Qwen4 included: ~3K prefill 714 on N1 against 1,035–1,037 on N2 and N3). With only 2 poly.13 loads,
  Gemma's and Tiel's poly.13 medians are pulled down by N1. Their later poly.13 loads are close to poly.12.
- **Loading:** poly.12 keeps the experts that do not fit in VRAM in the mapped GGUF files (load in 6–10 s here, from a warm file cache);
  poly.13 copies them into pinned memory with direct I/O (load in 36–100 s). See `<model>/<load>/verify/load-lines.txt`.
- **Needle:** Gemma 4 and Qwen3.6 found 3/3 at 32K and 9/9 on the ladder. Tiel found 2/3 at 32K on its first poly.13 load (at 10% depth
  it answered `madow-copper-504`, a misspelt key; ladder 9/9). A check right after the run, one fresh poly.12 load and one fresh poly.13
  load of Tiel, found 3/3 and 9/9 on both (`tiel-ud-q3_k_xl/needle-check/`, `STD-NEEDLE.csv`): 1 miss in 24 Tiel needle trials, not
  reproduced.

### Per-run data and logs

- `qwen4-ud-q4_k_xl/`: the Qwen4 runs (loads N1–N3, O1–O2, P1–P2), with `SUMMARY.csv`, `COMPARE.csv`, `NEEDLE.csv`, `loads.csv`,
  `ENV.txt`, `FAILURES.txt`, `journal/` (install, package check, setup console, run logs) and `run/` (the scripts). This folder is the
  first export of this run, unchanged; its own manifest is `qwen4-ud-q4_k_xl/SHA256SUMS-v1`.
- `gemma4-ud-q4_k_m/`, `qwen36-ud-q3_k_m/`, `tiel-ud-q3_k_xl/`: one folder per load with `setup/` (config), `A/` (strata_bench:
  `results.json`, its `README.md` and console), `polybench/`, `needle/`, `metrics/` (health, `/metrics`, VRAM and free RAM during the
  run), `journal/` (server console, VRAM before load), `verify/` (card check, load lines), `engine.log`, `engine-starts.csv`;
  `repeat-check.txt` per model.
- `STD-SUMMARY.csv`, `STD-COMPARE.csv`, `STD-loads.csv`, `STD-NEEDLE.csv`, `STD-ENV.txt`, `STD-FAILURES.txt`, `run-std/` (scripts and
  logs). `VERSION.txt` explains the two parts.
- `SHA256SUMS` covers every file above. `README.md`, `tables.py` and `tables.md` are added beside it.

## Correctness and limitations

There were **0 failed requests and 0 stops**:

- Every `setup.py` exited 0, for poly.13 and poly.12.
- All 22 benchmark loads and the 2 needle-check loads reached `health: loaded` and answered the card check.
- Every tool exited 0, except `needle_bench` on Tiel's first poly.13 load (2 of 3 found, see above).
- Every `strata_bench` run had 0 failed requests.
- A first attempt of the Qwen4 run stopped before any tool ran (a bug in the run script); it is described in
  `qwen4-ud-q4_k_xl/FAILURES.txt`. Nothing was measured in it.

Limits:

- Speed only, plus the needle tests: no quality or vision data. One card.
- Few loads: Qwen4 3 poly.13 / 2 poly.12, Gemma 4 and Tiel 2 / 1, Qwen3.6 4 / 3.
- The Qwen4 comparison mixes engine and default-config changes (VRAM reserve, starting profile), as described above.
- Only 4 of the 10 standard models were run (see [Models not run](#models-not-run)).
