# UNOFFICIAL community benchmark: Swift-Qwen4-35B-A3B Q4_K_XL on AMD Radeon RX 6700 XT (poly.13)

Measured on 2026-12-12 (UTC) by @firetussin, in answer to a
[request on issue #16](https://github.com/simplexai-labs/PolyStrata/issues/16#issuecomment-7648601227).

**This run is UNOFFICIAL.**

- Swift-Qwen4-35B-A3B is not a model that PolyStrata's `setup.py` offers or pins.
- The config is poly.13 `setup.py`'s own Qwen4 UD-Q4_K_XL config with only the model path and the model id changed. The log and
  expert-profile paths were also changed, to keep Swift's files apart from Qwen4's.
- Swift's shard 2 is byte-identical to Unsloth's Qwen4 UD-Q4_K_XL shard 2 (setup's pin).

The card, PolyStrata v0.2.20-poly.13 package and tools are the same as in the same-day official run
[`2026-12-12-rx6700xt-poly13-official`](../2026-12-12-rx6700xt-poly13-official/). Its Qwen4 numbers are the reference here, together
with Qwen4 loads run in the same session as Swift.

**In short:**
- Swift loads and runs unchanged on the poly.13 rdna2 HIP package.
- Its speed is the same as Qwen4 within noise.
- It found every needle up to 28K tokens.
- It answered 10 of 10 easy prompts with thinking on, as Qwen4 did.
- On these easy prompts it did not use fewer thinking tokens: 801 against 675 in total. This set does not test the model card's
  long-reasoning claim (see the limits).

## Hardware and software

- GPU: AMD Radeon RX 6700 XT 12 GB (gfx1031), PCIe 4.0 x16, stock power cap.
- CPU: Ryzen 5 3600 (6 cores, 10 threads visible to the container). RAM: 56 GiB visible to the container.
- OS: Debian 13 in an LXC container on Proxmox VE 9, kernel 7.0.14-32-pve.
- PolyStrata v0.2.20-poly.13 (`7c055a76`), rdna2 HIP package `71eddb27e6111acd` (engine 0.1.66, bundled ROCm 10.2.0a20260930). The
  package and its checks are described in the official run's README.
- This PC's own server was stopped for the whole run (09:42–10:19Z), and nothing else used the GPU.

## Model and configuration

- **Swift-Qwen4-35B-A3B Q4_K_XL** by UkisAI: [ukisai/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF),
  Apache 2.0, repo commit `660ec6cb`. Its model card describes a fine-tune of Qwen4-35B-A3B that keeps the base MTP head and uses
  fewer thinking tokens.
  - Shard 1: 24,719,106,016 bytes, SHA-256 `c0b1a157…7df712`, equal to the LFS hash from the Hugging Face API.
  - Shard 2: LFS hash `419b9385…dc4b4`, the same as Unsloth's Qwen4 UD-Q4_K_XL shard 2. The copy already on this PC was re-hashed
    (equal) and hard-linked rather than downloaded. See [`MODEL-FILES.txt`](MODEL-FILES.txt).
  - The GGUF's architecture is `qwen4exp`, and its embedded chat template is identical to Qwen4 UD-Q4_K_XL's and to the one the server
    uses ([`setup/chat-template-check.txt`](setup/chat-template-check.txt)). Its `general.name` is `Src`.
- **Config:** [`setup/strata-swift-qwen4.json`](setup/strata-swift-qwen4.json) is setup's `strata-qwen4-ud-q4_k_xl.json` with only
  `--model`, `model_name`/`display_name`, the log path and the `--expert-profile` path changed
  ([`setup/config-swift-qwen4.diff`](setup/config-swift-qwen4.diff)).
  - Settings: 32K context, `--conversation-cache-mib auto` and `--kv-whole`, bound to 127.0.0.1. No opt-in flags; images off.
  - Swift's expert profile starts from the profile poly.13 ships for Qwen4 (`terminal/data/profiles/qwen4exp-40x256.prof`), as
    `setup.py` does for a new Qwen4 pack.
- **Qwen4 in the same session:** a copy of setup's Qwen4 config that only points at a snapshot of its pack profile, restored before
  each load ([`setup/config-qwen4-baseline.diff`](setup/config-qwen4-baseline.diff)). The model is the 2026-12-07 pinned shard 1.

## Method

1. **Speed.** The official run's method (#452), on Swift:
   - `polystrata.py benchmark` ×3 at its defaults and ×3 with `--prompt-tokens 24000`. It sends no thinking setting.
   - `tools/strata_bench.py --runs 3 --clients 2 --long` ×1, which turns thinking off.
   - Every run had a fresh load, 7 loads in all.
   - Then same-session `strata_bench` pairs (a Qwen4 load, then a Swift load). The first pair had a gap over 5%, so two more pairs
     followed.
2. **Context.** `tools/needle_bench.py`, one fresh load per model: 32k at depths 10/50/90, then the ladder 8k, 16k and 32k at
   10/50/90. The 48k and 60k steps of earlier reports do not fit the 32K setup context.
3. **Quick quality and thinking tokens, thinking ON.** One fresh load per model, the same 10 requests for both
   ([`run/quality/quality.py`](run/quality/quality.py)).
   - Prompts: GSM8K test rows 0–4 (`openai/gsm8k`, `740312ad`) and HumanEval tasks 0–4 (`openai/openai_humaneval`, `7dce6050`).
   - Request: `reasoning_effort: "high"`, temperature 0.6, top_p 0.95, top_k 20, `max_tokens` 4096, one sample per prompt.
   - GSM8K is graded on the number after `####`.
   - HumanEval is graded by running the answer's code against the dataset's own tests, unprivileged, with a 10 s timeout. On the
     datasets' reference answers the grader passes all 10, and it fails a wrong body.
   - Thinking tokens are the tokens of `reasoning_content`, counted by the server's own `/v1/messages/count_tokens`.

Stop rules (none fired): free RAM under 4 GiB, GPU junction at 105 °C, free disk under 15 GB.

## Results

B (`strata_bench.py`) for Swift, from `results/swift/B/B-official/<run>/results.json`:

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Swift-Qwen4-35B-A3B Q4_K_XL, short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 70.6 (58.1-83.4) | 0.90 (0.83-1.39) |
| Swift-Qwen4-35B-A3B Q4_K_XL, 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 (24-24) | 3 | 937.2 (899.7-1031.7) | not measured | 4.47 (4.36-4.99) |
| Swift-Qwen4-35B-A3B Q4_K_XL, 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 (24-24) | 3 | 1296.5 (1215.3-1317.1) | not measured | 12.99 (12.95-13.84) |
| Swift-Qwen4-35B-A3B Q4_K_XL, agent session, follow-up turns | 14914 (14886-14941) at the last turn | 11966 (11938-11993) at the last turn | up to 64 | 3 | 806.2 (663.0-839.2) | 75.7 (58.1-89.6) | 4.37 (2.99-4.83) |

Medians and ranges over the requests that returned a token. The 32K row is not measured: the tool skips it at a 32K context.
[`tables.py`](tables.py) writes this table from the per-request data and checks it against the table `strata_bench.py` wrote beside
`results.json`.

### Speed

Medians in tok/s. The Qwen4 row is the same-day official run.

| Model | Short-prompt decode | ~31K prefill | ~31K decode | MTP acceptance (A, median) | B chat decode | B 4K prefill | B 16K prefill | B agent decode | B 2-client total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Swift-Qwen4-35B-A3B Q4_K_XL (UNOFFICIAL) | 63.0 | 1,261 | 66.9 | 77.4% | 70.6 | 937 | 1,296 | 75.7 | 45.0 |
| Qwen4-35B-A3B UD-Q4_K_XL (official) | 63.6 | 1,264 | 68.0 | 79.0% | 70.4 | 948 | 1,278 | 74.5 | 45.3 |

Same-session `strata_bench` pairs, each load fresh:

| strata_bench | Qwen4 per load | Swift per load | Qwen4 median | Swift median | Swift vs Qwen4 |
| --- | --- | --- | ---: | ---: | ---: |
| chat decode | 63.8 / 69.0 / 69.2 | 68.9 / 66.5 / 69.3 | 69.0 | 68.9 | -0.1% |
| agent decode | 63.9 / 72.4 / 69.0 | 70.8 / 70.4 / 71.2 | 69.0 | 70.8 | +2.6% |
| 2-client total | 46.7 / 45.1 / 43.2 | 44.7 / 45.5 / 45.5 | 45.1 | 45.5 | +0.7% |
| 4K prefill | 1008.9 / 929.5 / 909.9 | 1009.0 / 947.5 / 946.0 | 929.5 | 947.5 | +1.9% |
| 16K prefill | 1246.5 / 1268.6 / 1194.0 | 1230.0 / 1267.4 / 1284.9 | 1246.5 | 1267.4 | +1.7% |

- **Speed is the same within noise.** The medians over the 3 pairs are within 3%, and the official-method numbers are within about 3% of
  the official Qwen4 run.
- The single pairs swung more: the worst gaps were 10.8%, 3.6% and 7.6%, changing sign from pair to pair.
- Swift's MTP acceptance (77.4%) is close to Qwen4's (79.0%), which fits a fine-tune that kept the base MTP head.

### Context

| Model | Found | Largest prompt, tokens |
| --- | ---: | ---: |
| Swift-Qwen4-35B-A3B Q4_K_XL | 12 of 12 | 28,045 |
| Qwen4-35B-A3B UD-Q4_K_XL | 12 of 12 | 28,045 |

### Quick quality and thinking tokens (thinking ON)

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

- Both models answered all 10 correctly.
- Swift thought less on 4 prompts and more on 4, with 2 the same. In total it used 801 thinking tokens against Qwen4's 675.
- Both models thought only briefly (3–295 tokens), and no request came near the server's 3,072-token thinking cap.
- **This does not test the long-reasoning claim.** These items are easy, and there is one sample per prompt at temperature 0.6.
  Whether Swift thinks less on hard problems needs a harder set with several samples per prompt.

## Correctness and limitations

- **0 failures:** all 22 loads reached `health: loaded`, every tool exited 0, no stop rule fired, and nothing was rerun.
- **UNOFFICIAL:** not a setup.py model, not pinned, and a hand-changed config (model path and id only).
- **Scope:** one card, one session, the Q4_K_XL size only, and 32K context only.
- **Quality:** 10 easy prompts with one sample each. It is a smoke test, not a quality benchmark.
- **References:** the official Qwen4 row used setup's config and its pack profile. The same-session Qwen4 loads used a profile snapshot.
- The Qwen4 row in `SUMMARY.csv` and the speed table is copied from the official run's folder, where its raw files are.

## Files

- `results/swift/`: the 7 official-method loads.
- `results/swift-vs-qwen4/`: the 6 pair loads, with `diff-pair<N>.txt`.
- `results/context/`: the needle loads.
- `results/quality/`: the quality loads, with every request, reasoning and answer in `quality/<model>.json`.
- `results/engine-*.log`: the engine logs.
- Derived tables: `SUMMARY.csv`, `COMPARE-swift-qwen4.csv`, `NEEDLE.csv` and `QUALITY.csv`. `LOADLINES.txt` holds expert placement per
  load.
- `MODEL-FILES.txt`, `ENV.txt` and `FAILURES.txt`.
- `setup/`: configs, diffs, profile hashes and the template check.
- `run/`: scripts and logs, with paths replaced.
- `SHA256SUMS` covers the export as it was written. The export's own report is listed there as `README.md` and is kept unchanged as
  [`EXPORT-README.md`](EXPORT-README.md). This README, `tables.md` and `tables.py` were added for this pull request, and `tables.py`
  checks every file against `SHA256SUMS`.
