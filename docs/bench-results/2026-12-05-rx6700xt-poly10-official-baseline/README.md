# Ten models on an RX 6700 XT 12 GB (AMD HIP), poly.10 setup defaults

Community measurement, 2026-12-04/05 (UTC). PolyStrata **v0.2.20-poly.10** (`df2c3ff3`) with the ready-made rdna2 HIP engine
`strata-poly` 0.1.66, downloaded by `setup.py` itself. **Every config was written by poly.10's own `setup.py` with its defaults
for this PC, and nothing was edited by hand.** There is no locally built engine, no hand-written config and no wrapper. All
results come from one card.

Ten configs, in run order:

- Qwen3.6-35B-A3B UD-Q4_K_M and UD-Q3_K_M
- Gemma 4 26B-A4B UD-Q4_K_M, UD-Q3_K_M and QAT-UD-Q4_K_XL
- Groot 19B-A3B Q4_K_M
- Ornith 1.5 35B-A3B APEX-I-Compact
- Tiel Coder 35B-A3B UD-Q3_K_XL
- **Qwen4-35B-A3B** UD-Q4_K_XL
- Inkling 2 Mini UD-Q4_K_XL

`setup.py` says of this package that it was "built, not tested on a real RX 6000 card". This report is that test. As far as we
know, the Qwen4-35B-A3B numbers are the first on RX 6000 hardware; `docs/AMD_HIP.md` notes HIP "has not yet been measured on
physical AMD" for it.

There were **0 failures and 0 refusals**:

- Every `setup.py` exited 0.
- Every load of the 70 reached `health: loaded`.
- Every tool exited 0.
- Every `strata_bench` run had 0 failed requests.
- Nothing was rerun or repaired.

`strata bench run` (the draft protocol) was not used. The tools are the two that the model docs and the community quick check use.

## Setup

- PolyStrata v0.2.20-poly.10, tag commit `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3`: a fresh checkout, with the server venv
  from its `requirements.txt`.
- Engine: `setup.py` downloaded `strata-poly-linux-x64-hip-rdna2-da0e075dee237a14.tar.gz` (179,709,258 bytes, SHA-256
  `36fc737d…3e74`) and checked it against the GitHub asset digest.
  - `BUILD.json`: engine 0.1.66, source `da0e075dee237a14`, archs gfx1030/1031/1032, bundled ROCm 10.2.0a20260930, vision none.
- `setup.py` ran once per config:
  - Command: `setup.py --family <f> --model <size> --yes --no-start --data-dir <dir> --host 127.0.0.1 --port 8099`.
  - Each run had its own HOME, so settings and caches stayed apart from this PC's production install.
  - Its console and the files it wrote are in `<config>/setup/`: `setup-console.txt`, `strata-<config>.json` and `run-<config>.sh`.
  - The server was started with that `run-<config>.sh`.
- Defaults `setup.py` chose for this card:
  - `--max-context 32768`, `--conversation-cache-mib auto` and `--kv-whole`, bound to 127.0.0.1 with no key.
  - No thread or VRAM-reserve flag. The engine chose 7 CPU threads.
  - Family extras: Qwen3.6 `--tail-skip 6`. Inkling `--attn-requant q5_k --loop-bf16 --tail-skip 4`, setup's small-card mode.
- `--conversation-cache-mib auto` resolved to 8,192 MiB with 4 parked conversations, at all 70 loads.
- Expert profiles start empty, because setup ships none for these families. The engine writes its counts into the pack on stop,
  so loads 2–7 of each config used the counts left by the earlier loads.
- **Images are off for every config.** `setup.py` turns images off on AMD ("the image encoder is a CUDA program"), so the
  Gemma 4 and Groot results here are text only. The earlier vision-on runs are summarised [below](#earlier-poly9-runs-on-this-card).
- Model files: every file was checked against `setup.py`'s byte and SHA-256 pins before the runs, and all match
  (`run/pincheck.json`).
  - Inkling 2 Mini UD-Q4_K_XL was downloaded by `setup.py` for this run: 17,629,760,736 bytes, `e6427665…3cd3`, equal to the pin.
  - The other files were reused from earlier downloads.
  - MiniCPM-V and LFM2.5 were removed from this PC beforehand and are not measured.

## Method

- **A: `polystrata.py benchmark --model <name> --port 8099`** (the poly.10 copy).
  - The tool's defaults: 256 output tokens, a short prompt plus about 3K and 10K tokens. The benchmark sends no thinking
    setting (`--think` applies only to `polystrata.py chat`), so each model ran at the server's default thinking.
  - Run 3 times, then 3 more times with `--prompt-tokens 24000` (about 31–32K tokens).
  - Each run had a fresh server start.
  - Every run also sends the short prompt, so the short-prompt figures are pooled over all 6 loads.
- **B: `tools/strata_bench.py --runs 3 --clients 2 --long`** (SHA-256 `ab049046…115f`, the same copy as earlier reports), on a
  fresh server start. The tool skips its 32K step because the context is 32K.
- Isolation:
  - This PC's production server was stopped for the whole run (23:37:33Z to 01:08:00Z), and nothing else used the GPU.
  - Every server was bound to 127.0.0.1, and the clients ran on the same machine.
  - Every request the engine served is in `<config>/engine-requests.csv`: 58 per config, with the count per load in `loads.csv`.
  - `/metrics` was saved before and after every load, and health at every load (`metrics/`).
- One attempt per config. All medians in the tables were recomputed from the raw JSON and match `SUMMARY.csv`.

## Hardware

- **GPU:** AMD Radeon RX 6700 XT 12 GB (gfx1031), PCIe 4.0 x16, stock power cap 211 W.
- **Driver:** the in-tree amdgpu of kernel 7.0.14-29-pve.
- **CPU and memory:** Ryzen 5 3600 (6 cores, 10 threads visible to the container). 56 GiB of RAM visible to the container. NVMe SSD.
- **OS:** Debian 13 in an LXC container on Proxmox VE 9, Python 3.13.5. Firmware versions are in `ENV.txt`.

## Results

### Headline

Medians, in tokens per second. "Short-prompt decode" is A's short prompt over 6 loads. "~31K" is A with `--prompt-tokens 24000`
over 3 loads. The B columns are as `strata_bench` printed them. "MTP kept" is pooled over every A request.

| Model | Experts in VRAM (load 1) | Short-prompt decode | ~31K prefill | ~31K decode | B chat decode | B 4K prefill | B 16K prefill | B 2-client total | MTP kept (A) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-35B-A3B UD-Q4_K_M | 4,257 of 10,496 | 98.6 | 852 | 74.9 | 102.0 | 1,200 | 1,154 | 55.4 | 83% |
| Qwen3.6-35B-A3B UD-Q3_K_M | 5,828 of 10,496 | 114.0 | 899 | 81.4 | 108.4 | 1,483 | 1,176 | 58.2 | 81% |
| Gemma 4 26B-A4B UD-Q4_K_M | 1,858 of 3,840 | 86.2 | 830 | 58.9 | 75.9 | 1,008 | 1,008 | 44.1 | 72% |
| Gemma 4 26B-A4B UD-Q3_K_M | 2,659 of 3,840 | 87.5 | 884 | 70.3 | 76.8 | 1,153 | 1,017 | 45.2 | 70% |
| Gemma 4 26B-A4B QAT-UD-Q4_K_XL | 2,472 of 3,840 | 88.8 | 864 | 67.2 | 85.5 | 1,059 | 1,048 | 44.2 | 70% |
| Groot 19B-A3B Q4_K_M | 4,356 of 5,248 | 98.5 | 930 | 79.6 | 88.5 | 1,699 | 1,235 | 51.6 | 76% |
| Ornith 1.5 35B-A3B APEX-I-Compact | 5,906 of 10,496 | 92.4 | 845 | 65.2 | 90.0 | 1,283 | 1,117 | 49.1 | 78% |
| Tiel Coder 35B-A3B UD-Q3_K_XL | 5,852 of 10,496 | 91.2 | 882 | 71.3 | 93.9 | 1,187 | 1,194 | 47.5 | 72% |
| **Qwen4-35B-A3B UD-Q4_K_XL** | 3,525 of 10,496 | 68.3 | 1,013 | 65.6 | 67.2 | 938 | 1,036 | 44.4 | 75% |
| Inkling 2 Mini UD-Q4_K_XL | 1,707 of 3,072 | 45.3 | 480 | 38.1 | 45.2 | 579 | 559 | 33.6 | drafting off |

Notes:

- **Qwen4** decodes slower than the other 35B-A3B models on this card (about 67–68 against 90–114), but it has the fastest
  prefill at 31K (1,013 tok/s, 31.8 s to the first token).
- **Inkling 2 Mini:** drafting is off by design. poly.10's `setup.py` skips Inkling's DFlash2 drafter on AMD HIP (and when only part of the experts fit, as here), as `docs/models/inkling.md` says. It does not download the drafter, which is a separate repo, not part of the GGUF. The engine reported `drafting: off` at every load and offered 0 drafts, as expected.
- **Short prompt:** with 256 output tokens and the server's default thinking, it often ends while the model is still
  thinking. That is the tool's default and is reported as it is.
- **VRAM column:** "VRAM" in `polystrata.py benchmark` is the whole card's peak use, 11.57–11.66 GiB in every run.

Per-prompt detail, as median (min–max) over the loads, is in [`tables.md`](tables.md). It is regenerated from the raw files by
[`tables.py`](tables.py).

### Against earlier reports from this card

The settings differ from the poly.9 runs in #424 and #449 (hand-written configs, vision on/off), so this is not a controlled
engine test. Still, the Gemma 4 figures line up (Q4_K_M / Q3_K_M / QAT):

- `strata_bench` chat decode, the same tool copy: 75.9 / 76.8 / 85.5 here, against 73 / 74 / 85 on poly.9.
- `polystrata.py benchmark` prefill at 31K: 830 / 884 / 864 here, against 821 / 855 / 842.

`polystrata.py benchmark`'s short-prompt decode is higher here (86–89 against 57–72). Part of that is the pooling over 6 loads
described above, so we do not read it as an engine gain.

## Earlier poly.9 runs on this card

Two earlier PRs measured this card on v0.2.20-poly.9 (engine 0.1.66, `b9eced7b`) with hand-written configs. We closed them in
favour of this all-official baseline. The parts this baseline cannot repeat with setup defaults are summarised here; their raw
files stay in those PRs.

- **Gemma 4 26B-A4B, three sizes, vision on and off** ([#449](https://github.com/simplexai-labs/PolyStrata/pull/449)).
  - Vision used a CPU `strata-vision` compiled from the poly.9 checkout, because the AMD package has no picture reader. Vision on
    and off measured the same within noise, and a one-image smoke test passed for each size.
  - Extended context, UD-Q4_K_M only: a 249,017-token prompt, at the full 262,144 context, read at 221 tok/s (18.8 min of
    prefill) in both vision modes. It is not a standard suite, and the prompts were about 9% under target.
- **Groot 19B-A3B Q4_K_M** ([#424](https://github.com/simplexai-labs/PolyStrata/pull/424)).
  - Extended context: a 261,487-token prompt at the full 262,144 context read at 191 tok/s, 22.8 min to the first token, in
    both vision modes.
  - 64K tuning, labelled nonstandard: `--kv q8_0` with `STRATA_HIP_SPLIT_ATTEND=2` raised decode after a 62,573-token prompt
    from about 56 to about 78 tok/s, with prefill unchanged.
    - These appear to be the first RDNA2 numbers for that setting (AMD_HIP.md measured RDNA1).
    - A planted-fact recall check at 60K passed 3/3 with and without it.
    - `--kv q8_0` alone, a 512 MiB reserve and 6 threads gave no gain. Each config ran twice.

## Files

- `<config>/`, one folder for each of the 10 configs, holds:
  - `setup/`: `setup.py`'s console, and the config and start script it wrote (paths replaced).
  - `A-polystrata-benchmark/`: JSON and console for each run.
  - `B-strata_bench/`: `results.json`, the tool's `README.md` and its console.
  - `metrics/`: health and `/metrics` before and after each of the 7 loads.
  - `journal/`: the server console per load, scrubbed.
  - `engine-requests.csv` (load 1–6 = A default runs 1–3 then 24000 runs 1–3, load 7 = B), `loads.csv`, `experts-at-load.txt`
    and `server-starts.txt`.
- `SUMMARY.csv`: medians per config.
- `FAILURES.txt` and `ENV.txt`: full setup, hashes, hardware and times.
- `run/`: the scripts and logs that drove setup and the runs, and the pin checks.
- `SHA256SUMS`: covers every file above. `tables.md`, `tables.py` and this README are added beside it.

Engine logs are in `journal/`, scrubbed of paths and addresses. This is speed only: no quality or vision data.
