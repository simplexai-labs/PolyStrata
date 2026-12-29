# Raon-1 mini

Back to [README.md](../../README.md)

**Raon-1 mini** by KRAFTON: 28.8B parameters, 4.3B of them used for each token, from a GGUF of about 20 GB
(Q4_K_M). It is experimental here, runs on NVIDIA cards only, and setup does not install it yet. It has run on one
machine: Windows 11, an RTX 5080 (16 GB), a Ryzen 7 9800X3D and 32 GB of RAM.

Its GGUFs are `general.architecture` `raon1`. Upstream llama.cpp does not run them; KRAFTON's fork does (branch
`raon-1-mini`), and this engine follows that fork's graph.

## What the model is

- 25 layers with four residual streams joined by hyper-connections.
- 18 layers keep a recurrent state (RDA, a delta rule with a write gate apart from its erase gate). The other 7 read
  the whole context through a cache of 576 values a token (MLA with keys that have no rotation): 8,064 bytes of VRAM
  a token for all of them.
- The first layer's FFN is dense. The others have 128 routed experts (6 used) and a shared one. Every FFN uses the
  SiTU activation.
- Five of the MoE layers add a reasoning-effort vector to their output. The GGUF names the efforts `low`, `medium`,
  `high`, `xhigh` and `max`, and its default is `high`. `STRATA_RAON_EFFORT=<name>` picks another one; a number is
  taken as the vector's weight.
- No draft block: run it with `--no-draft`.

## Running it

Make the tokenizer folder from the GGUF:

```
python terminal/tools/strata_tokenizer.py --gguf raon-1-mini-Q4_K_M.gguf --out <folder>
```

Then give the server a run config with `"exe"` set to a `strata-poly` built from source, `"args"` with
`--model raon-1-mini-Q4_K_M.gguf --no-draft --max-context 262144`, and `"tokenizer"` set to `<folder>/tokenizer`.
KRAFTON's suggested sampling is temperature 1.0, top_p 0.95, top_k 20, min_p 0 and presence penalty 1.5.

## How it compares with llama.cpp

Same file (`raon-1-mini-Q4_K_M.gguf`), same card, KRAFTON's llama.cpp fork at commit c7997d4. strata-poly was given
llama.cpp's greedy answer and compared with its 10 likeliest tokens at each step: 4 prompts of 4 to 2,961 tokens,
138 steps.

| Same top token | KL median | KL mean | KL max |
| ---: | ---: | ---: | ---: |
| 137 of 138 (99.3%) | 2.9e-6 | 1.9e-3 | 3.7e-2 |

The tokenizer gives the same ids as llama.cpp's on 18 test strings (Korean, Japanese, Chinese, numbers, code, emoji
and combining marks). Through the server: Korean chat, thinking on and off, and a tool call and its arguments.

## How fast is it?

Through the server, one request at a time, thinking off, a 256K context (`--max-context 262144`). Each prompt hides
two codes in filler text and asks for them; every answer was right. One run each.

| Prompt | Time to the answer | Reads the prompt at about |
| ---: | ---: | ---: |
| 18,866 tokens | 5.4 s | 3,500 tokens/s |
| 99,540 tokens | 56.5 s | 1,760 tokens/s |
| 230,378 tokens | 256.1 s | 900 tokens/s |

Short chat answers came at 66 to 80 tokens/s, prompt included. The card held 1,843 to 2,108 of the 3,072 routed
experts; the CPU ran the others.

Not run yet: AMD, Intel and Mac builds, several requests at once, KV cache formats other than fp16, and setup.
