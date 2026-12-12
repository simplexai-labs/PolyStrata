# UNOFFICIAL: Swift-Qwen4-35B-A3B Q4_K_XL against Qwen4-35B-A3B UD-Q4_K_XL on PolyStrata poly.13, RX 6700 XT

Measured on 2026-12-12 (UTC), 09:42–10:19Z, on one AMD Radeon RX 6700 XT 12 GB (gfx1031) with the PolyStrata v0.2.20-poly.13 rdna2 HIP package
(engine 0.1.66, the same install and card as the same-day official run `poly13-official-rx6700xt-20261212`).

**This is UNOFFICIAL.** Swift is not a model PolyStrata's `setup.py` offers or pins. Its config is setup's own Qwen4 UD-Q4_K_XL config with
only the model path, the model name and the expert-profile path changed. The numbers are one card and one session, and they are not a
community benchmark.

## Model

- Swift-Qwen4-35B-A3B Q4_K_XL by UkisAI ([ukisai/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF),
  Apache 2.0, repo commit `660ec6cb`). The repo describes it as a fine-tune of Qwen4-35B-A3B that keeps the base MTP head and uses fewer
  thinking tokens.
- Shard 1: 24,719,106,016 bytes. Its SHA-256 `c0b1a157…7df712` equals the LFS hash from the HF API.
- Shard 2: byte-identical to Unsloth's Qwen4 UD-Q4_K_XL shard 2 (`419b9385…dc4b4`, setup's pin). It was not downloaded: the file on this PC
  was re-hashed and hard-linked. See `MODEL-FILES.txt`.
- The chat template embedded in the Swift GGUF is identical to Qwen4's and to the one the server uses (`setup/chat-template-check.txt`).
- The baseline is Qwen4-35B-A3B UD-Q4_K_XL with the 2026-12-07 pinned shard 1, as setup verified it that morning.

## Config

- `setup/strata-swift-qwen4.json` is poly.13 setup's `strata-qwen4-ud-q4_k_xl.json` with only `--model`, `model_name`/`display_name`, the log
  and `--expert-profile` changed (`setup/config-swift-qwen4.diff`).
- Settings: 32K context, `--conversation-cache-mib auto`, `--kv-whole`, bound to 127.0.0.1. There are no opt-in flags.
- Swift's expert profile starts from the profile poly.13 ships for Qwen4 (`data/profiles/qwen4exp-40x256.prof`), as setup does for a new
  Qwen4 pack.
- The Qwen4 baseline loads use a copy of setup's Qwen4 config that points at a snapshot of its pack profile. The snapshot is restored before
  each load (`setup/config-qwen4-baseline.diff`).

## Method and results

### 1. Speed

Swift ran the official run's method (#452): `polystrata.py benchmark` ×3 at its defaults and ×3 with `--prompt-tokens 24000`, then
`tools/strata_bench.py --runs 3 --clients 2 --long` ×1. Every run had a fresh load, 7 loads in all. `SUMMARY.csv` puts it beside the
same-day official Qwen4 row (medians, tok/s):

| Model | Short-prompt decode | ~31K prefill | ~31K decode | MTP kept (A, median) | B chat decode | B 4K prefill | B 16K prefill | B agent decode | B 2-client total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Swift Q4_K_XL (this run) | 63.0 | 1,261 | 66.9 | 77.4% | 70.6 | 937 | 1,297 | 75.7 | 45.0 |
| Qwen4 UD-Q4_K_XL (official, same day) | 63.6 | 1,264 | 68.0 | 79.0% | 70.4 | 948 | 1,278 | 74.5 | 45.3 |

Then came same-session `strata_bench` pairs: Qwen4 first, then Swift, each with a fresh load from its own profile snapshot. The first pair
showed a worst gap of 10.8%, which is over 5%, so two more pairs followed (`COMPARE-swift-qwen4.csv`):

| strata_bench | Qwen4 per load | Swift per load | Qwen4 median | Swift median | Swift vs Qwen4 |
| --- | --- | --- | ---: | ---: | ---: |
| chat decode | 63.8 / 69.0 / 69.2 | 68.9 / 66.5 / 69.3 | 69.0 | 68.9 | −0.1% |
| agent decode | 63.9 / 72.4 / 69.0 | 70.8 / 70.4 / 71.2 | 69.0 | 70.8 | +2.6% |
| 2-client total | 46.7 / 45.1 / 43.2 | 44.7 / 45.5 / 45.5 | 45.1 | 45.5 | +0.7% |
| 4K prefill | 1008.9 / 929.5 / 909.9 | 1009.0 / 947.5 / 946.0 | 929.5 | 947.5 | +1.9% |
| 16K prefill | 1246.5 / 1268.6 / 1194.0 | 1230.0 / 1267.4 / 1284.9 | 1246.5 | 1267.4 | +1.7% |

**Speed is the same within noise.** The large single-pair gaps change sign from pair to pair (pair 1 Swift +10.8% agent decode, pair 2
−3.6% chat decode, pair 3 +7.6% 16K prefill). The medians are within 3%. Swift's MTP acceptance is close to Qwen4's, which fits a fine-tune
that kept the base MTP head.

### 2. Context

`tools/needle_bench.py`, one fresh load per model, ran 32k at depths 10/50/90, then the ladder 8k, 16k and 32k at 10/50/90 (`NEEDLE.csv`).
The 48k and 60k steps of earlier reports do not fit the 32K setup context and were not run.

- **Both models found every needle: 12 of 12 each**, up to 28,045 prompt tokens.

### 3. Quick quality and thinking tokens (thinking ON)

- **Prompts:** 10 public prompts, one fresh load per model, the same requests for both (`run/quality/quality.py`, `QUALITY.csv`).
  - GSM8K test rows 0–4 (`openai/gsm8k`, dataset commit `740312ad`).
  - HumanEval tasks 0–4 (`openai/openai_humaneval`, `7dce6050`).
- **Request:** `reasoning_effort: "high"`, temperature 0.6, top_p 0.95, top_k 20, `max_tokens` 4096, one sample per prompt.
- **Grading:**
  - GSM8K: the number after `####` (else the last number) against the reference.
  - HumanEval: the answer's code with the dataset's own tests, in an unprivileged process with a 10 s timeout.
  - Run on the datasets' reference answers, the grader passes all 10, and it fails a wrong body.
- **Thinking tokens:** the tokens of `reasoning_content`, counted by the server's own `/v1/messages/count_tokens`.

| | Correct | Thinking tokens, total | Completion tokens, total |
| --- | ---: | ---: | ---: |
| Swift Q4_K_XL | 10/10 | 801 | 2,150 |
| Qwen4 UD-Q4_K_XL | 10/10 | 675 | 2,044 |

- Both models answered all 10 correctly.
- **The thinking-token claim is not shown on this set.**
  - Both models thought briefly: 3–295 tokens per prompt, and no request came near the server's 3,072-token thinking cap.
  - Swift used fewer thinking tokens on 4 prompts and more on 4, and tied on 2 (`QUALITY.csv`). In total it used slightly more.
  - These items are easy, and there is one sample per prompt at temperature 0.6. A harder set with several samples would be needed to
    test the claim.

## Correctness and limits

- **Clean run:** 0 failures. Every load reached `health: loaded`, every tool exited 0, no stop rule fired, and nothing was rerun.
- **Scope:** one card, one session and the Q4_K_XL size only. No long-context run beyond 32K.
- **Quality check:** 10 easy prompts with one sample each. It is a smoke test, not a quality benchmark.
- **The two Qwen4 references differ:**
  - The morning official run used setup's config and its own pack profile.
  - The same-session pairs used a profile snapshot taken after the morning runs.
  - Both are labelled in the tables.

## Files

- `results/swift/`: the 7 official-method loads (A JSON and console, B `results.json`, metrics, per-load journals, watcher logs).
- `results/swift-vs-qwen4/`: the 6 pair loads and `diff-pair<N>.txt`.
- `results/context/`: the needle loads.
- `results/quality/`: the quality loads, with every request, reasoning and answer in `quality/<model>.json`.
- `results/engine-*.log`: the engine logs.
- Derived tables: `SUMMARY.csv`, `COMPARE-swift-qwen4.csv`, `NEEDLE.csv` and `QUALITY.csv`. `LOADLINES.txt` holds expert placement per
  load.
- `MODEL-FILES.txt`, `ENV.txt` and `FAILURES.txt`.
- `setup/`: configs, diffs, profile hashes and the template check.
- `run/`: scripts and logs, with paths replaced.
- `SHA256SUMS`: covers every file.
