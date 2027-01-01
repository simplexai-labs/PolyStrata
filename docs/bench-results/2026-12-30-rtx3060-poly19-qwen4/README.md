# Community benchmark on NVIDIA RTX 3060 12 GB

Measured on 2026-12-30 by firetussin. Qwen4-35B-A3B UD-Q4_K_XL (Unsloth Dynamic v3.5) on the poly.19 Windows CUDA package across three fresh loads on one card.

## Hardware and software

- RTX 3060 12 GB, Xeon W-2145 (8 cores, 16 threads), 64 GB RAM, NVMe SSD, PCIe 3.0 x16.
- Windows 11 build 26300, NVIDIA driver 621.47, engine built with CUDA 13.0 (driver reports 13.5).
- PolyStrata v0.2.20-poly.19 (`9a018224`), release binary `strata-poly` 0.1.66 (`3232ad0b3c8f8aaf`, commit `fe7b13db`, asset `strata-poly-windows-x64-48f533fef5ea3daa.zip`, SHA-256 `1f46e2e171d8f929a9df5fa296ef439363f2464dbf2abf7f8ee612b1555fc5af`).
- Idle Windows desktop on this GPU (~474 MiB VRAM before load), 170 W power limit.

## Model and configuration

- [Pinned repository and SHA-256 checksums](https://github.com/simplexai-labs/PolyStrata/blob/9a01822424c06dafb7811f2abb2f0eb14f4b8b4b/terminal/setup.py#L1544) for `Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` (Unsloth Dynamic v3.5, SHA-256 verified).
- Vision off. No custom packs or profiles; each load started from the bundled `terminal/data/expert-profile-qwen4.txt`.
- 32,768 tokens, `--vram-reserve-mib 960`, `--conversation-cache-mib auto`, default KV, streaming, prefill and RAM settings.
- Embedded MTP on, thinking off, temperature 0, no calibration or speed projection.

```text
python serve/server.py --engine strata --config strata-qwen4-ud-q4_k_xl.json --port 8099
```

## Method

From `terminal/`, reset the expert profile to the bundled `data/expert-profile-qwen4.txt` and start a fresh server for each of three loads (`N1`–`N3`). After the ready check, run [`python tools/strata_bench.py --url http://127.0.0.1:8099 --clients 2 --long`](https://github.com/simplexai-labs/PolyStrata/blob/9a01822424c06dafb7811f2abb2f0eb14f4b8b4b/terminal/tools/strata_bench.py). Discard one warm-up chat and a 1K prompt. Keep the expert cache warm within each load. Repeat each test three times with fresh tags, retaining conversation history within each agent session (`corpus_sha256`: `78bed9bcc3e1`). Output caps were 100 tokens per chat, 24 per fresh prompt, 64 per agent turn and 128 per client. On `N1`, also run `python tools/needle_bench.py` at defaults and with `--lengths 8k,16k,32k --depths 10,50,90`.

## Results

Medians and ranges across the three load medians (`N1`–`N3`). Runs count requests, agent follow-up turns or two-client bursts. Rates use engine timings except for burst totals over wall time. TTFT is per request over HTTP, excluding loading (28.7–35.1 s to ready). Two clients shared one server slot, so latency includes queueing.

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Qwen4 short chat | 57 | 0 | 100 | 27 | 204.7 (204.4–210.8) | 84.4 (81.0–86.2) | 0.29 (0.29–0.29) |
| Qwen4 4K | 4020 | 0 | 24 | 9 | 1257.5 (974.3–1258.5) | 79.3 (27.6–80.0) | 3.21 (3.21–4.15) |
| Qwen4 16K | 16058 | 0 | 24 | 9 | 1721.8 (1703.8–1724.2) | 85.7 (85.1–86.7) | 9.37 (9.36–9.47) |
| Qwen4 agent session | 9120 (9100–9121) | 5789 (5769–5789) | 58 (52–61) | 45 | 974.7 (964.1–979.4) | 81.5 (77.8–82.3) | 3.19 (3.19–3.22) |
| Qwen4 2 clients | not measured | not measured | 256 | 9 | not measured | 68.8 (65.6–70.5) | 1.35 (1.28–1.36) |

Per-load JSON — Qwen4 [N1](qwen4-ud-q4_k_xl/N1/results.json), [N2](qwen4-ud-q4_k_xl/N2/results.json), [N3](qwen4-ud-q4_k_xl/N3/results.json)

The engine loaded 3,575 of 10,496 routed experts into VRAM initially (6.9 GiB) and settled at 3,482–3,483 expert slots (6,782–6,783 MiB expert cache) with 1,181 MiB of free VRAM reported after the suite. Whole-load GPU samples peaked at 11,533–11,731 MiB VRAM, 64–65 °C and 157.3 W. Two-client request latency was 3.10 (1.80–4.68) seconds across all 18 requests. No requests failed. The suite skipped the 32K prompt because it exceeded the 32,768-token context.

## Correctness and limitations

All three loads replied `ready`. On `N1`, `tools/needle_bench.py` found 3/3 needles at 32K (28,057–28,058 prompt tokens) and 9/9 across the 8K/16K/32K ladder at 10%/50%/90% depth. No quality or vision evaluation was run.

One 4K prompt load (`N1`) had a slower median (974.3 tok/s prompt, 27.6 tok/s decode) than `N2` (1,257.5 / 79.3) and `N3` (1,258.5 / 80.0), widening the 4K range; all three loads reached 69.0–69.1% conversation cache hits on the agent session. Compared with the earlier [poly.18 report on this card](https://github.com/simplexai-labs/PolyStrata/pull/1320) (which used driver 591.59 and the prior Unsloth Qwen4 shard 1), decode rose across every suite (short chat 84.4 vs 81.5 tok/s, 4K 79.3 vs 72.2, 16K 85.7 vs 81.9, agent 81.5 vs 75.4, 2 clients 68.8 vs 67.4) while 4K/16K prefill stayed within ~1.4% (1,257.5 vs 1,274.0 and 1,721.8 vs 1,745.8); the agent corpus hash changed (`78bed9bcc3e1` vs `db5b617cae17`) and no same-day poly.18 vs poly.19 A/B was run.
