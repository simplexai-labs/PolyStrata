# BasinKV on a physical AMD GPU: RX 6700 XT 12 GB, Qwen4 and Qwen3.6 at 128K

Community measurement, 2026-12-05 (UTC), PolyStrata **v0.2.20-poly.10** (`df2c3ff3`) with the ready-made rdna2 HIP engine
`strata-poly` 0.1.66, downloaded by `setup.py`. [`docs/BASINKV.md`](../../BASINKV.md) says of HIP: "compiled and linked cleanly…
not yet executed on physical AMD GPU hardware". As far as we know, this is the first run of `--basinkv` on one.

**Result: it works on gfx1031.**

- It ran with no crash, out-of-memory error, HIP error or garbage output, and 0 failures.
- The needle check passed **24 of 24**.
- Decode stayed flat out to a 125K-token prompt.

Every config was written by poly.10's own `setup.py`. Nothing was edited by hand, and there was no local build and no wrapper.
All results come from one card.

## Results in short

At a 125K-token prompt (`polystrata.py benchmark --prompt-tokens 94000`):

| | Decode, tok/s | Prefill, tok/s | Time to first token | Experts in VRAM | Needle check |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6 UD-Q4_K_M, `--basinkv` | **102.3** | 338.9 | 369 s | 4,547 of 10,496 | 9/9 |
| Qwen3.6 UD-Q4_K_M, plain | 35.2 | 352.2 | 356 s | 3,101 of 10,496 | 3/3 |
| Qwen4 UD-Q4_K_XL, `--basinkv` | **69.5** | 324.8 | 386 s | 3,873 of 10,496 | 9/9 |
| Qwen4 UD-Q4_K_XL, plain | 49.5 | **863.6** | **145 s** | 2,432 of 10,496 | 3/3 |

1. **Decode stays flat.** With BasinKV, decode barely moves from a 7.6K prompt to a 125K one:
   - Qwen3.6: 97.5 → 102.3 tok/s.
   - Qwen4: 71.7 → 69.5 tok/s.

   At 125K that is about 2.9× plain for Qwen3.6 and about 1.4× for Qwen4. The fixed, small KV footprint on the card leaves more room
   for experts: about 1,450 more for each model than plain at the same 128K context.
2. **The engine's footprint matches the doc.** The engine printed the same line at every BasinKV load: GPU 134.4 MiB (hot 44.0 +
   index 89.4 + meta 1.0) and pinned RAM 1,430.0 MiB, with quest index, int8 host tier, resident 2,048 and cap 8. That is exactly
   the 128K quest + int8 + MTP row in `docs/BASINKV.md`, measured there on an RTX 4090 D.
3. **Qwen4's prefill is much slower with BasinKV at long prompts; Qwen3.6's is not.**
   - Qwen4 at 125K: 325 tok/s with BasinKV against 864 plain, so the first token takes 386 s instead of 145 s.
   - The gap is already there at about 32K: 748 tok/s here, against 1,013 for the 32K setup default in
     [#452](https://github.com/simplexai-labs/PolyStrata/pull/452).
   - Qwen3.6 prefill is about the same with and without BasinKV (339 against 352 at 125K, 830 against 852 at 32K).
   - The 4090 D table in `docs/BASINKV.md` shows the same direction for Qwen4 at 128K: native FP16 4,393 tok/s, BasinKV
     2,323–2,482. That is about 45% lower there and about 62% lower here.

   Why plain Qwen3.6 is already slow at 125K while plain Qwen4 is not, we can't tell from these runs. For prompts longer than a few
   thousand tokens, though, the choice on this card is a trade-off: BasinKV for decode, plain for reading a long prompt once.

## Setup

- PolyStrata v0.2.20-poly.10, tag commit `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3`, the same checkout and engine package as
  #452: `strata-poly-linux-x64-hip-rdna2-da0e075dee237a14.tar.gz`, SHA-256 `36fc737d…3e74`, engine 0.1.66.
- Configs, all by `setup.py … --yes --no-start --data-dir <dir> --host 127.0.0.1 --port 8099`:

  | Folder | `setup.py` options |
  | --- | --- |
  | `q4-bkv128k/` | `--family qwen4 --model UD-Q4_K_XL --context 131072 --basinkv` |
  | `q36-bkv128k/` | `--family qwen36 --model UD-Q4_K_M --context 131072 --basinkv` |
  | `q4-128k/` | `--family qwen4 --model UD-Q4_K_XL --context 131072` (plain reference) |
  | `q36-128k/` | `--family qwen36 --model UD-Q4_K_M --context 131072` (plain reference) |

  - What setup wrote: `--conversation-cache-mib auto` (8,192 MiB, 4 slots) and `--kv-whole`. MTP draft on, as setup configures it.
    The engine chose 7 threads. Qwen3.6 also got `--tail-skip 6`.
  - BasinKV options stayed at setup's defaults (resident 2,048, cap 8, quest index, int8 host tier).
  - Each folder's `setup/` holds setup's console, the `strata-*.json` and the `run-*.sh` it wrote.
- Model files are the same as #452, where they match setup's pins. Images are off (setup's AMD default).

## Method

- **Speed:** `polystrata.py benchmark --model <name> --port 8099 --prompt-tokens N` (the official tool).
  - N = 6000, 24000, 47000 and 94000, which is about 7.6K, 31.9K, 62.7K and 125.1K prompt tokens.
  - One N per fresh load, so no prompt reuses another's prefix.
  - The BasinKV configs had 3 loads per N. The plain references had **one load, at 94000 only**.
- **Recall:** PolyStrata's `terminal/tools/needle_bench.py --url http://127.0.0.1:8099 --lengths 32k,64k,128k --depths 10,50,90`
  (SHA-256 `a4facf1f…dfa0`, as on main), with thinking off and greedy decoding.
  - The needle sits far outside the 2,048-token hot slab at every depth.
  - The tool's lengths come out 14–18% under the label, because it cuts the text by characters. The real prompt sizes are in
    `NEEDLE.csv`: "128k" is 107.8K tokens.
- **Isolation:**
  - This PC's production server was stopped from 02:14:34Z to 05:03:45Z, and nothing else used the GPU. The same window also held a
    separate llama.cpp comparison, which is not part of this PR.
  - Every server was bound to 127.0.0.1, and the clients ran on the same machine.
  - Each load has its health, `/metrics` before and after, the server journal and the engine's per-request lines.
- One attempt per config. Nothing was rerun, and every tool exited 0 (`FAILURES.txt`). The tables were recomputed from the raw JSON
  by [`tables.py`](tables.py) and match `SUMMARY.csv`.

## Hardware

- **GPU:** AMD Radeon RX 6700 XT 12 GB (gfx1031), PCIe 4.0 x16, stock power cap 211 W, in-tree amdgpu (kernel 7.0.14-29-pve).
- **CPU and memory:** Ryzen 5 3600, 10 threads visible to the container. 56 GiB of RAM visible to the container. NVMe SSD.
- **OS:** Debian 13 in an LXC container on Proxmox VE 9.

## Detail

Per prompt, median (min–max). Generated by `tables.py` into [`tables.md`](tables.md):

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

## Caveats

- One card. The plain references are a single load at 125K only, and their recall was checked at 128k only.
- "VRAM" in `polystrata.py benchmark` is the whole card. PolyStrata fills free VRAM with experts, so it is about 11.6 GiB in every
  run, and "experts in VRAM" is the comparable figure. RAM is the container's.
- Setup writes one expert-profile pack per model, so the four configs share one per model. The engine updates it on stop, so later
  loads start from the counts earlier ones wrote.
- `/metrics` has no BasinKV field. The footprint comes from the engine's own load line (`experts-at-load.txt`).
- Speed and needle recall only: no other quality data, and no vision.

## Files

- `<config>/`:
  - `setup/`: setup's console, config and start script.
  - `A/`: JSON and console for each load.
  - `needle/`: `needle.json` and `needle.txt`.
  - `metrics/`: health and `/metrics` before and after each load.
  - `journal/`: the server console per load.
  - `engine.log`, `engine-requests.csv`, `loads.csv`, `experts-at-load.txt` and `server-starts.txt`.
- `SUMMARY.csv`, `NEEDLE.csv`, `FAILURES.txt`, `ENV.txt`, and `run/`: the scripts and logs that drove setup and the runs.
- `SHA256SUMS` covers every exported file. `tables.md`, `tables.py` and this README are added beside it.
