import json, glob, csv, statistics as st, re, sys
E = "."
CFGS = [r["config"] for r in csv.DictReader(open(f"{E}/SUMMARY.csv"))]
SUM = {r["config"]: r for r in csv.DictReader(open(f"{E}/SUMMARY.csv"))}
def med(v): return st.median(v) if v else None
def rng(v, f="{:,.1f}"):
    v=[x for x in v if x is not None]
    return "—" if not v else f"{f.format(st.median(v))} ({f.format(min(v))}–{f.format(max(v))})"
out=[];p=out.append;mism=[]
def chk(cfg,col,mine,tol=0.051):
    s=SUM[cfg][col]
    if s=="" and mine is None: return
    if s=="" or mine is None or abs(float(s)-mine)>tol*max(1,abs(mine))/ (1 if tol<1 else 1): mism.append((cfg,col,s,mine))
A=[];B=[];X=[]
for c in CFGS:
    rows={}
    nfiles={}
    for kind in ["default","24000"]:
        fs=sorted(glob.glob(f"{E}/{c}/A-polystrata-benchmark/A-{kind}-run*.json")); nfiles[kind]=len(fs)
        for f in fs:
            for r in json.load(open(f))["runs"]:
                key=r["prompt"] if r["prompt"]!="long-24000" else "24000"
                rows.setdefault(key,[]).append(r)
    keys=list(rows)
    def g(k,fld): return [r[fld] for r in rows.get(k,[])]
    # keys: short, 2000, 8000, 24000 (names as the tool writes them)
    ks=[k for k in keys if k!="24000"]
    short,p3k,p10k=ks[0],ks[1],ks[2]
    allr=[r for rs in rows.values() for r in rs]
    off=sum(r["mtp_offered"] for r in allr); mtp=sum(r["mtp_accepted"] for r in allr)/off if off else None
    accs=[r["mtp_acceptance"] for r in allr if r.get("mtp_acceptance") is not None]
    A.append((c,rows,short,p3k,p10k,mtp,nfiles))
    chk(c,"A_short_decode",med(g(short,"decode_tok_s")))
    chk(c,"A_3K_prefill",med(g(p3k,"prefill_tok_s")))
    chk(c,"A_10K_prefill",med(g(p10k,"prefill_tok_s")))
    chk(c,"A_31K_prefill",med(g("24000","prefill_tok_s")))
    chk(c,"A_31K_ttft_s",med(g("24000","ttft_s")))
    chk(c,"A_31K_decode",med(g("24000","decode_tok_s")))
    chk(c,"A_mtp_acceptance_median",med(accs),0.002)
    R=json.load(open(f"{E}/{c}/B-strata_bench/results.json"))["results"]
    allreq=R["chat"]["requests"]+[q for k in R["prompts"] for q in (R["prompts"][k].get("request_list") or [])]
    bfail=sum(1 for q in R["chat"]["requests"] if not q["ok"])+len(R["failures"])+R["clients"]["errors"]
    ch=R["chat"]["requests"]; bm=sum(q["drafts_accepted"] for q in ch)/max(1,sum(q["drafts_offered"] for q in ch))
    B.append((c,R,bm,bfail))
    chk(c,"B_chat_decode",R["chat"]["decode_tps"]["median"]); chk(c,"B_4K_prompt",R["prompts"]["4K"]["prompt_tps"]["median"])
    chk(c,"B_16K_prompt",R["prompts"]["16K"]["prompt_tps"]["median"]); chk(c,"B_agent_decode",R["agent"]["turn_decode_tps"]["median"])
    chk(c,"B_2clients_total",R["clients"]["total_tps"]["median"])
    # loads / requests
    L=list(csv.DictReader(open(f"{E}/{c}/loads.csv")))
    er=list(csv.DictReader(open(f"{E}/{c}/engine-requests.csv")))
    X.append((c,L,len(er),[l["expert_slots_vram"] for l in L],{l["conversation_cache_mib"] for l in L},{l["images"] for l in L},{l["health_loaded"] for l in L}))
names={"qwen36-ud-q4_k_m":"Qwen3.6-35B-A3B UD-Q4_K_M","qwen36-ud-q3_k_m":"Qwen3.6-35B-A3B UD-Q3_K_M","gemma4-ud-q4_k_m":"Gemma 4 26B-A4B UD-Q4_K_M","gemma4-ud-q3_k_m":"Gemma 4 26B-A4B UD-Q3_K_M","gemma4-qat-ud-q4_k_xl":"Gemma 4 26B-A4B QAT UD-Q4_K_XL","groot-q4_k_m":"Groot 19B-A3B Q4_K_M","ornith-apex-i-compact":"Ornith 1.5 35B-A3B APEX-I-Compact","tiel-ud-q3_k_xl":"Tiel Coder 35B-A3B UD-Q3_K_XL","qwen4-ud-q4_k_xl":"Qwen4-35B-A3B UD-Q4_K_XL","inkling-ud-q4_k_xl":"Inkling 2 Mini UD-Q4_K_XL"}
p("#### Headline (medians; A = 3 fresh loads per prompt, B = strata_bench)\n")
p("| Model | Short-prompt decode | ~31K prefill | ~31K decode | B chat decode | B 4K prefill | B 16K prefill | 2-client total | MTP kept (A) |")
p("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for (c,rows,short,p3k,p10k,mtp,_),(_,R,bm,_) in zip(A,B):
    m=lambda k,f: med([r[f] for r in rows[k]])
    p(f"| {names[c]} | {m(short,'decode_tok_s'):.1f} | {m('24000','prefill_tok_s'):,.0f} | {m('24000','decode_tok_s'):.1f} | {R['chat']['decode_tps']['median']:.1f} | {R['prompts']['4K']['prompt_tps']['median']:,.0f} | {R['prompts']['16K']['prompt_tps']['median']:,.0f} | {R['clients']['total_tps']['median']:.1f} | {mtp*100:.0f}% |" if mtp else
      f"| {names[c]} | {m(short,'decode_tok_s'):.1f} | {m('24000','prefill_tok_s'):,.0f} | {m('24000','decode_tok_s'):.1f} | {R['chat']['decode_tps']['median']:.1f} | {R['prompts']['4K']['prompt_tps']['median']:,.0f} | {R['prompts']['16K']['prompt_tps']['median']:,.0f} | {R['clients']['total_tps']['median']:.1f} | n/a |")
p("\n#### A detail: polystrata.py benchmark, median (min–max) of 3 fresh loads; the short prompt is pooled over all 6 loads\n")
p("| Model | Prompt, tokens | Prefill, tok/s | Decode, tok/s | TTFT, s | Peak card VRAM |")
p("| --- | ---: | ---: | ---: | ---: | ---: |")
for c,rows,*_ in A:
    for k,rs in rows.items():
        pts=sorted({r['prompt_tokens'] for r in rs})
        p(f"| {names[c]} | {'/'.join(f'{x:,}' for x in pts)} | {rng([r['prefill_tok_s'] for r in rs])} | {rng([r['decode_tok_s'] for r in rs])} | {rng([r['ttft_s'] for r in rs],'{:.2f}')} | {max(r['vram_peak_gib'] for r in rs):.2f} GiB |")
p("\n#### Loads\n")
p("| Model | Loads | Engine requests | Experts in VRAM, load 1 → 7 | Conversation cache | Images |")
p("| --- | ---: | ---: | --- | --- | --- |")
for c,L,ner,ex,cc,im,hl in X:
    p(f"| {names[c]} | {len(L)} ({'all healthy' if hl=={'True'} else hl}) | {ner} | {ex[0]} → {ex[-1]} | {'/'.join(cc)} MiB | {'off' if im=={'False'} else im} |")
print("\n".join(out))
print("\n<!-- checks -->",file=sys.stderr)
for c,_,_,_,_,_,nf in A: 
    if nf!={"default":3,"24000":3}: print("FILECOUNT",c,nf,file=sys.stderr)
for c,_,_,bf in B:
    if bf: print("BFAIL",c,bf,file=sys.stderr)
print("SUMMARY mismatches:",mism,file=sys.stderr)
