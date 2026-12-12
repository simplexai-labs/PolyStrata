"""Recompute the tables in tables.md (UNOFFICIAL Swift-Qwen4 run) from the raw JSON in this folder and check them against the
export's CSVs: SUMMARY.csv (Swift row), COMPARE-swift-qwen4.csv, NEEDLE.csv and QUALITY.csv.

It also writes the Results table of the report template in docs/COMMUNITY_BENCHMARKS.md from Swift's strata_bench.py
results.json, checks it against the table the tool wrote into the README.md beside it, and checks that this folder's
README.md carries it unchanged. It checks every file against the export's SHA256SUMS. The export's own report is listed
there as README.md and is kept byte for byte as EXPORT-README.md.

The Qwen4 row of SUMMARY.csv is copied from the same-day official run (2026-12-12-rx6700xt-poly13-official); its raw files are
in that folder, not here.

Helpers are those of 2026-12-12-rx6700xt-poly13-official/tables.py.
Run: python tables.py   (writes tables.md next to this file; the checks go to stderr; exit 1 on a mismatch)
"""
import json, glob, csv, statistics as st, re, sys, os, hashlib
import statistics

# ---- Report-template Results table (docs/COMMUNITY_BENCHMARKS.md), from strata_bench.py's results.json
# Every cell is recomputed from the individual requests in results.json, with the statistics strata_bench.py uses
# (median and range over the requests that returned a token, rounded to 3 places before printing).
# The agent row adds two cells the tool prints as "see below": the reused tokens at the last turn and the prompt
# speed over the follow-up turns. The 4K/16K/32K rows give the generated tokens as counted (the tool prints "24 cap").
# The other cells are checked against the Results table that strata_bench.py wrote into its own README.md.
TEMPLATE_HEAD = ["| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | "
                 "Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |",
                 "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |"]


def sb_stat(values):
    v = [x for x in values if isinstance(x, (int, float))]
    if not v:
        return None
    return {"median": round(statistics.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3), "n": len(v)}


def sb_fmt(s, digits=1):
    if not s:
        return "not measured"
    return f"{s['median']:.{digits}f} ({s['min']:.{digits}f}-{s['max']:.{digits}f})"


def sb_template_rows(results_path, label):
    """[(row cells), ...] for one strata_bench.py results.json; cells as strings."""
    R = json.load(open(results_path, encoding="utf-8"))["results"]
    rows = []
    good = [q for q in R["chat"]["requests"] if q["ok"]]
    if good:
        rows.append([f"{label}, short chat", sb_fmt(sb_stat(q["prompt_tokens"] for q in good), 0), "0",
                     sb_fmt(sb_stat(q["generated_tokens"] for q in good), 0), str(len(good)), "not measured",
                     sb_fmt(sb_stat(q["decode_tps"] for q in good)), sb_fmt(sb_stat(q["ttft_s"] for q in good), 2)])
    for k, v in R["prompts"].items():
        good = [q for q in v["requests"] if q["ok"]]
        rows.append([f"{label}, {k} prompt, fresh", sb_fmt(sb_stat(q["prompt_tokens"] for q in good), 0),
                     sb_fmt(sb_stat(q["reused_tokens"] or 0 for q in good), 0),
                     sb_fmt(sb_stat(q["generated_tokens"] for q in good), 0), str(len(good)),
                     sb_fmt(sb_stat(q["prompt_tps"] for q in good)), "not measured",
                     sb_fmt(sb_stat(q["ttft_s"] for q in good), 2)])
    a = R.get("agent")
    if a:
        follow = [[d for d in s if d["ok"] and d["turn"] > 0] for s in a["sessions"]]
        follow = [s for s in follow if s]
        turns = [d for s in follow for d in s]
        rows.append([f"{label}, agent session, follow-up turns",
                     sb_fmt(sb_stat(s[-1]["prompt_tokens"] for s in follow), 0) + " at the last turn",
                     sb_fmt(sb_stat(s[-1]["reused_tokens"] for s in follow), 0) + " at the last turn",
                     "up to 64", str(len(follow)), sb_fmt(sb_stat(d["prompt_tps"] for d in turns)),
                     sb_fmt(sb_stat(d["decode_tps"] for d in turns)), sb_fmt(sb_stat(d["ttft_s"] for d in turns), 2)])
    return rows


def sb_tool_rows(readme_path):
    """The Results table rows that strata_bench.py wrote into its README.md, keyed by configuration."""
    out, on = {}, False
    for line in open(readme_path, encoding="utf-8"):
        if line.startswith("| Configuration |"):
            on = True
            continue
        if on and line.startswith("| ---"):
            continue
        if on and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            out[cells[0]] = cells
        elif on:
            break
    return out


def sb_check(rows, label, readme_path):
    """Differences between our rows and the tool's own table (the cells we fill differently are skipped)."""
    tool, bad = sb_tool_rows(readme_path), []
    for r in rows:
        key = r[0][len(label) + 2:]
        t = tool.get(key)
        if t is None:
            bad.append(f"{label} {key}: not in the tool's README")
            continue
        for i, (mine, theirs) in enumerate(zip(r, t)):
            if i == 0:
                continue
            if key.endswith("prompt, fresh") and i == 3:
                # the tool prints "24 cap"; we print the counted tokens, which must all be 24
                if theirs != "24 cap" or mine != "24 (24-24)":
                    bad.append(f"{label} {key} generated: {mine} vs {theirs}")
                continue
            if key.startswith("agent") and i in (2, 5):
                if theirs != "see below":
                    bad.append(f"{label} {key} col {i}: tool has {theirs}")
                continue
            if mine != theirs:
                bad.append(f"{label} {key} col {i}: {mine} vs {theirs}")
    return bad


def md_rows(rows):
    return ["| " + " | ".join(r) + " |" for r in rows]


def readme_has(readme_path, lines):
    """True when the README carries these table lines, in order, as one block."""
    if not os.path.isfile(readme_path):
        return False
    text = open(readme_path, encoding="utf-8").read()
    return "\n".join(lines) in text


E = os.path.dirname(os.path.abspath(__file__))
def bdir(run_dir):
    f = glob.glob(os.path.join(run_dir, "*", "results.json"))
    if len(f) != 1: sys.exit(f"expected one results.json under {run_dir}, found {len(f)}")
    return os.path.dirname(f[0])
def med(v): return st.median(v) if v else None
f1 = lambda x, d=1: "" if x is None else f"{x:.{d}f}"
out = []; p = out.append; bad = []

# ---- SHA256SUMS (README.md of the export -> EXPORT-README.md)
for line in open(f"{E}/SHA256SUMS", encoding="utf-8"):
    h, f = line.rstrip("\n").split("  ", 1)
    g = "EXPORT-README.md" if f == "README.md" else f
    if hashlib.sha256(open(f"{E}/{g}", "rb").read()).hexdigest() != h: bad.append(("SHA256SUMS", f))

# ---- SUMMARY (Swift row) from the A JSON and B results.json
rows = {}
for kind in ("default", "24000"):
    for f in sorted(glob.glob(f"{E}/results/swift/A/A-{kind}-run*.json")):
        for r in json.load(open(f))["runs"]:
            rows.setdefault(r["prompt"] if r["prompt"] != "long-24000" else "24000", []).append(r)
g = lambda k, fld: med([r[fld] for r in rows.get(k, [])])
accs = [r["mtp_acceptance"] for rs in rows.values() for r in rs if r.get("mtp_acceptance") is not None]
BD = bdir(f"{E}/results/swift/B/B-official"); B = json.load(open(f"{BD}/results.json"))["results"]
bfail = sum(1 for q in B["chat"]["requests"] if not q["ok"]) + len(B["failures"]) + B["clients"]["errors"]
mine = {"A_short_decode": f1(g("short", "decode_tok_s")), "A_3K_prefill": f1(g("long-2000", "prefill_tok_s")), "A_10K_prefill": f1(g("long-8000", "prefill_tok_s")),
        "A_31K_prefill": f1(g("24000", "prefill_tok_s")), "A_31K_ttft_s": f1(g("24000", "ttft_s")), "A_31K_decode": f1(g("24000", "decode_tok_s")),
        "A_mtp_acceptance_median": f1(med(accs), 3), "B_chat_decode": f1(B["chat"]["decode_tps"]["median"], 2),
        "B_4K_prompt": f1(B["prompts"]["4K"]["prompt_tps"]["median"], 2), "B_16K_prompt": f1(B["prompts"]["16K"]["prompt_tps"]["median"], 2),
        "B_agent_first_token_s": f1(B["agent"]["turn_ttft_s"]["median"], 2), "B_agent_decode": f1(B["agent"]["turn_decode_tps"]["median"], 2),
        "B_2clients_total": f1(B["clients"]["total_tps"]["median"], 2), "B_failed_requests": str(bfail)}
SUM = list(csv.DictReader(open(f"{E}/SUMMARY.csv"))); sw = SUM[0]; q4 = SUM[1]
for k, v in mine.items():
    if sw[k] != v: bad.append(("SUMMARY", k, sw[k], v))
nA = {k: len(glob.glob(f"{E}/results/swift/A/A-{k}-run*.json")) for k in ("default", "24000")}
if nA != {"default": 3, "24000": 3}: bad.append(("A file count", nA))

trows = sb_template_rows(f"{BD}/results.json", "Swift-Qwen4-35B-A3B Q4_K_XL")
bad += sb_check(trows, "Swift-Qwen4-35B-A3B Q4_K_XL", f"{BD}/README.md")
template = TEMPLATE_HEAD + md_rows(trows)
if not readme_has(f"{E}/README.md", template): bad.append("README.md does not carry the template Results table as written here")
p("#### Report-template Results table (Swift, B: strata_bench.py, results.json)\n"); out.extend(template); p("")

p("#### Headline: Swift (this run) and Qwen4 (same-day official run, copied from 2026-12-12-rx6700xt-poly13-official)\n")
p("| Model | Short-prompt decode | ~31K prefill | ~31K decode | MTP acceptance (A, median) | B chat decode | B 4K prefill | B 16K prefill | B agent decode | B 2-client total |")
p("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for lab, r in (("Swift-Qwen4-35B-A3B Q4_K_XL (UNOFFICIAL)", sw), ("Qwen4-35B-A3B UD-Q4_K_XL (official)", q4)):
    p(f"| {lab} | {float(r['A_short_decode']):.1f} | {float(r['A_31K_prefill']):,.0f} | {float(r['A_31K_decode']):.1f} | {float(r['A_mtp_acceptance_median'])*100:.1f}% | "
      f"{float(r['B_chat_decode']):.1f} | {float(r['B_4K_prompt']):,.0f} | {float(r['B_16K_prompt']):,.0f} | {float(r['B_agent_decode']):.1f} | {float(r['B_2clients_total']):.1f} |")

# ---- same-session pairs
def brows(path):
    R_ = json.load(open(path))["results"]
    o = {"chat_decode": R_["chat"]["decode_tps"]["median"], "agent_decode": R_["agent"]["turn_decode_tps"]["median"], "clients_total": R_["clients"]["total_tps"]["median"]}
    for k, v in R_["prompts"].items():
        if v.get("prompt_tps"): o[f"prompt_{k}"] = v["prompt_tps"]["median"]
    return o
c = f"{E}/results/swift-vs-qwen4/B"; pairs = sorted({int(m) for m in re.findall(r"pair(\d+)", " ".join(os.listdir(c)))})
Q = [brows(f"{bdir(f'{c}/Q4-pair{k}')}/results.json") for k in pairs]; W = [brows(f"{bdir(f'{c}/SW-pair{k}')}/results.json") for k in pairs]
CMP = list(csv.DictReader(open(f"{E}/COMPARE-swift-qwen4.csv")))
LABEL = {"chat_decode": "chat decode", "agent_decode": "agent decode", "clients_total": "2-client total", "prompt_4K": "4K prefill", "prompt_16K": "16K prefill"}
p("\n#### Same-session strata_bench pairs (Qwen4 load, then Swift load; each from its own expert-profile snapshot)\n")
p("| strata_bench | Qwen4 per load | Swift per load | Qwen4 median | Swift median | Swift vs Qwen4 |"); p("| --- | --- | --- | ---: | ---: | ---: |")
for i, k in enumerate(W[0]):
    a = [r[k] for r in Q]; b = [r[k] for r in W]; ma, mb = med(a), med(b)
    row = [k, str(len(pairs)), " / ".join(f1(x) for x in a), " / ".join(f1(x) for x in b), f1(ma), f1(mb), f"{100*(mb/ma-1):+.1f}%"]
    if list(CMP[i].values()) != row: bad.append(("COMPARE", row, list(CMP[i].values())))
    p(f"| {LABEL[k]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} |")
for k in pairs:
    d = [abs(W[k-1][m] / Q[k-1][m] - 1) * 100 for m in W[0]]
    p(f"\nPair {k}: worst single-metric gap {max(d):.1f}%") if k == 1 else p(f"Pair {k}: worst single-metric gap {max(d):.1f}%")

# ---- needle
NC = list(csv.DictReader(open(f"{E}/NEEDLE.csv"))); nrows = []
for m in ("swift", "qwen4"):
    for kind in ("needle", "ladder"):
        for r in json.load(open(f"{E}/results/context/needle/{m}-{kind}.json")):
            nrows.append([m, kind, r["length"], str(r["depth"]), "FOUND" if r["found"] else "MISSED", str(r["prompt_tokens"]), str(r["seconds"])])
if [list(r.values()) for r in NC] != nrows: bad.append(("NEEDLE.csv differs",))
p("\n#### Needle (needle_bench.py: 32k at 10/50/90, then the ladder 8k, 16k, 32k at 10/50/90)\n")
p("| Model | Found | Largest prompt, tokens |"); p("| --- | ---: | ---: |")
for m, lab in (("swift", "Swift-Qwen4-35B-A3B Q4_K_XL"), ("qwen4", "Qwen4-35B-A3B UD-Q4_K_XL")):
    rr = [r for r in nrows if r[0] == m]
    p(f"| {lab} | {sum(r[4] == 'FOUND' for r in rr)} of {len(rr)} | {max(int(r[5]) for r in rr):,} |")

# ---- quality (thinking ON); GSM8K grading recomputed, HumanEval results as run (they need code execution)
def grade_math(ans, ref):
    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", ans) or re.findall(r"-?[\d,]*\.?\d+", ans)
    return bool(m) and abs(float(m[-1].replace(",", "")) - float(ref)) < 1e-6
qj = {m: json.load(open(f"{E}/results/quality/quality/{m}.json")) for m in ("swift", "qwen4")}
QC = list(csv.DictReader(open(f"{E}/QUALITY.csv")))
p("\n#### Quick quality, thinking ON (GSM8K test 0-4, HumanEval 0-4; one sample each, temperature 0.6)\n")
p("| Prompt | Swift correct | Swift thinking tokens | Qwen4 correct | Qwen4 thinking tokens |"); p("| --- | --- | ---: | --- | ---: |")
for i, (a, b) in enumerate(zip(qj["swift"]["rows"], qj["qwen4"]["rows"])):
    for r in (a, b):
        if r["kind"] == "math" and grade_math(r["content"], r["ref"]) != r["correct"]: bad.append(("math regrade", r["id"]))
    c_ = QC[i]
    if (str(a["correct"]), str(a["thinking_tokens"]), str(b["correct"]), str(b["thinking_tokens"])) != (c_["swift_correct"], c_["swift_thinking_tokens"], c_["qwen4_correct"], c_["qwen4_thinking_tokens"]):
        bad.append(("QUALITY.csv", a["id"]))
    p(f"| {a['id']} | {'yes' if a['correct'] else 'no'} | {a['thinking_tokens']} | {'yes' if b['correct'] else 'no'} | {b['thinking_tokens']} |")
ts = {m: sum(r["thinking_tokens"] for r in qj[m]["rows"]) for m in qj}; cs = {m: sum(bool(r["correct"]) for r in qj[m]["rows"]) for m in qj}
p(f"| **Total** | **{cs['swift']}/10** | **{ts['swift']}** | **{cs['qwen4']}/10** | **{ts['qwen4']}** |")
fewer = sum(a["thinking_tokens"] < b["thinking_tokens"] for a, b in zip(qj["swift"]["rows"], qj["qwen4"]["rows"]))
more = sum(a["thinking_tokens"] > b["thinking_tokens"] for a, b in zip(qj["swift"]["rows"], qj["qwen4"]["rows"]))
p(f"\nSwift thought less on {fewer} prompts, more on {more}, the same on {10 - fewer - more}.")

with open(f"{E}/tables.md", "w", encoding="utf-8", newline="\n") as f: f.write("\n".join(out) + "\n")
print("checks:", bad if bad else "all match", file=sys.stderr)
sys.exit(1 if bad else 0)
