import json, glob, csv, statistics as st, sys
E = sys.argv[1] if len(sys.argv) > 1 else "."
CF = {"q4-bkv128k": "Qwen4-35B-A3B UD-Q4_K_XL, BasinKV", "q4-128k": "Qwen4-35B-A3B UD-Q4_K_XL, plain",
      "q36-bkv128k": "Qwen3.6-35B-A3B UD-Q4_K_M, BasinKV", "q36-128k": "Qwen3.6-35B-A3B UD-Q4_K_M, plain"}
def rng(v, f="{:,.1f}"):
    return f.format(v[0]) if len(v) == 1 else f"{f.format(st.median(v))} ({f.format(min(v))}–{f.format(max(v))})"
print("#### Speed: `polystrata.py benchmark --prompt-tokens N`, one N per fresh load, median (min–max)\n")
print("| Config | Prompt, tokens | Loads | Prefill, tok/s | TTFT, s | Decode, tok/s | MTP kept |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for c, name in CF.items():
    rows = {}
    for f in sorted(glob.glob(f"{E}/{c}/A/*.json")):
        for r in json.load(open(f))["runs"]:
            if r["prompt"] != "short":
                rows.setdefault(r["prompt_tokens"], []).append(r)
    for k in sorted(rows):
        rs = rows[k]; off = sum(r["mtp_offered"] for r in rs)
        print(f"| {name} | {k:,} | {len(rs)} | {rng([r['prefill_tok_s'] for r in rs])} | {rng([r['ttft_s'] for r in rs])} | "
              f"{rng([r['decode_tok_s'] for r in rs])} | {sum(r['mtp_accepted'] for r in rs)/off*100:.0f}% |")
print("\n#### Recall: `terminal/tools/needle_bench.py --lengths 32k,64k,128k --depths 10,50,90`\n")
print("| Config | Length (real prompt tokens) | Depths 10 / 50 / 90 % |")
print("| --- | --- | --- |")
N = {}
for r in csv.DictReader(open(f"{E}/NEEDLE.csv")):
    N.setdefault((r["config"], r["length"]), []).append(r)
for (c, l), rs in N.items():
    print(f"| {CF[c]} | {l} ({int(rs[0]['prompt_tokens']):,}) | {' / '.join('found' if r['result']=='FOUND' else r['result'] for r in sorted(rs, key=lambda r:int(r['depth_pct'])))} |")
