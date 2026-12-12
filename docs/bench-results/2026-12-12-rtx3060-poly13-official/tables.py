"""Recompute every table in tables.md and the README from the raw files in this folder, and check them against
SUMMARY.csv, COMPARE.csv, NEEDLE.csv and loads.csv, and against the Results table strata_bench.py wrote beside each
results.json. Also checks that README.md carries the report-template Results table and the headline table unchanged.

Raw inputs, per load folder (N1 N2 N3 = poly.13 official, P1 P2 = poly.12 official, O1 O2 = UNOFFICIAL poly.13 on the
older Qwen4 shard 1):
  A/<dated>/results.json            strata_bench.py --clients 2 --long
  polybench/polystrata-benchmark.json  polystrata.py benchmark (N and P only)
  needle/needle.json, needle/ladder.json  needle_bench.py (N1 and O1 only)
  metrics/before.json (engine placement), metrics/vram.txt, metrics/memavail.txt, load_s.txt, journal/gpu-before-load.txt

Adapted from 2026-12-12-rx6700xt-poly13-official/tables.py (template-table code unchanged).
Layout: qwen4-ud-q4_k_xl/ = the Qwen4 runs (N P O loads, SUMMARY/COMPARE/NEEDLE/loads.csv); gemma4-ud-q4_k_m/, qwen36-ud-q3_k_m/,
tiel-ud-q3_k_xl/ = the standard models (N P loads; STD-SUMMARY.csv, STD-COMPARE.csv, STD-loads.csv at the top).
Run: python tables.py   (writes tables.md next to this file; the checks go to stderr; exit 1 on any mismatch)
"""
import csv, glob, json, os, statistics, sys

E = os.path.dirname(os.path.abspath(__file__))
Q4 = os.path.join(E, "qwen4-ud-q4_k_xl")   # the audited v1 export, unchanged
RUNS = ["N1", "O1", "P1", "N2", "O2", "P2", "N3"]
N, P, O = ["N1", "N2", "N3"], ["P1", "P2"], ["O1", "O2"]
NAME = {"N": "poly.13 official", "P": "poly.12 official", "O": "poly.13, older shard 1 (UNOFFICIAL)"}
T = "strata_bench --clients 2 --long"
PB = "polystrata.py benchmark"

# ---- report-template Results table (docs/COMMUNITY_BENCHMARKS.md), as in the RX 6700 XT poly.13 report -------------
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


def readme_has(lines):
    p = os.path.join(E, "README.md")
    return os.path.isfile(p) and "\n".join(lines) in open(p, encoding="utf-8").read()


def bdir(run, base=None):
    f = glob.glob(os.path.join(base or Q4, run, "A", "*", "results.json"))
    if len(f) != 1:
        sys.exit(f"expected one results.json under {run}/A, found {len(f)}")
    return os.path.dirname(f[0])


# ---- per-load values, recomputed from the raw files (the same rows and rounding as SUMMARY.csv) --------------------
def lines(path):
    return [l for l in open(path, encoding="utf-8").read().split("\n") if l.strip()]


def load_values(run, base=None):
    d = os.path.join(base or Q4, run)
    R = json.load(open(os.path.join(bdir(run, base), "results.json"), encoding="utf-8"))["results"]
    v = {(T, "chat", "decode median"): R["chat"]["decode_tps"]["median"],
         (T, "chat", "first token median"): round(R["chat"]["ttft_s"]["median"], 2)}
    for k, case in (("4K", "prompt-4k"), ("16K", "prompt-16k")):
        q = [x for x in R["prompts"].get(k, {}).get("requests", []) if x.get("ok")]
        v[(T, case, "prompt")] = round(statistics.median(x["prompt_tps"] for x in q), 1)
        v[(T, case, "first token")] = round(statistics.median(x["ttft_s"] for x in q), 2)
    ag = R["agent"]
    v[(T, "agent", "decode")] = ag["turn_decode_tps"]["median"]
    v[(T, "agent", "conversation cache hit")] = round(ag["hit_pct"]["median"], 2)
    v[(T, "agent", "turn first token")] = round(ag["turn_ttft_s"]["median"], 2)
    v[(T, "2 clients", "total decode")] = round(statistics.median(x["total_tps"] for x in R["clients"]["rounds"]), 2)
    for key, f in ((("needle_bench", "32k x3 depths", "found"), "needle.json"),
                   (("needle_bench ladder", "8k/16k/32k x3 depths", "found"), "ladder.json")):
        p = os.path.join(d, "needle", f)
        if os.path.exists(p):
            x = json.load(open(p, encoding="utf-8"))
            v[key] = f"{sum(1 for y in x if y['found'])}/{len(x)}"
        else:
            v[key] = "not run"
    pb = os.path.join(d, "polybench", "polystrata-benchmark.json")
    if os.path.exists(pb):
        for x in json.load(open(pb, encoding="utf-8"))["runs"]:
            if x["prompt"] == "short":
                v[(PB, "short", "decode")] = x["decode_tok_s"]
                v[(PB, "short", "TTFT")] = x["ttft_s"]
            else:
                v[(PB, x["prompt"], "prefill")] = x["prefill_tok_s"]
                v[(PB, x["prompt"], "decode")] = x["decode_tok_s"]
    vr = [l.split() for l in lines(os.path.join(d, "metrics", "vram.txt"))]
    mem = [int(l.split()[1]) for l in lines(os.path.join(d, "metrics", "memavail.txt"))]
    v[("run", "load", "model load")] = int(open(os.path.join(d, "load_s.txt"), encoding="utf-8").read().strip())
    v[("run", "whole run", "peak VRAM")] = max(int(x[1].rstrip(",")) for x in vr)
    v[("run", "whole run", "min MemAvailable")] = round(min(mem) / 1000, 1)
    v[("run", "whole run", "max GPU temperature")] = max(int(x[3].rstrip(",")) for x in vr)
    e = json.load(open(os.path.join(d, "metrics", "before.json"), encoding="utf-8"))["engine"]
    v[("load", "benchmark load", "experts in VRAM")] = e["expert_slots"]
    v[("load", "benchmark load", "VRAM reserve")] = e["reserve_mib"]
    v[("load", "benchmark load", "VRAM free after load")] = e["vram_free_mib"]
    g = open(os.path.join(d, "journal", "gpu-before-load.txt"), encoding="utf-8").readline().split(" ", 1)[1].split("|")[0].split(",")
    v[("load", "before load", "VRAM used (desktop)")] = int(g[0].split()[0])
    v[("load", "before load", "GPU temperature")] = int(g[2])
    return v, R


VAL, RES = {}, {}
for r in RUNS:
    VAL[r], RES[r] = load_values(r)

bad = []
# SUMMARY.csv: every row recomputed
SUM = list(csv.DictReader(open(os.path.join(Q4, "SUMMARY.csv"), encoding="utf-8")))
seen = set()
for row in SUM:
    k = (row["tool"], row["case"], row["metric"])
    mine = VAL[row["load"]].get(k)
    seen.add((row["load"], k))
    if mine is None and row["value"] == "":
        continue
    if mine is None or str(row["value"]) != str(mine):
        try:
            if abs(float(row["value"]) - float(mine)) < 1e-9:
                continue
        except (TypeError, ValueError):
            pass
        bad.append(("SUMMARY", row["load"], k, row["value"], mine))
for r in RUNS:
    for k in VAL[r]:
        if (r, k) not in seen:
            bad.append(("SUMMARY missing", r, k))


def stat(runs, k):
    xs = []
    for r in runs:
        try:
            xs.append(float(VAL[r].get(k)))
        except (TypeError, ValueError):
            pass
    return (statistics.median(xs), min(xs), max(xs), len(xs)) if xs else None


fmt = lambda x: "%g" % round(x, 2)
cell = lambda s: [fmt(s[0]), f"{fmt(s[1])}-{fmt(s[2])}", str(s[3])] if s else ["", "", ""]
pct = lambda a, b: f"{(b[0] - a[0]) / a[0] * 100:+.1f}%" if a and b and a[0] else ""
# COMPARE.csv: every row recomputed from the per-load values
CMP = list(csv.reader(open(os.path.join(Q4, "COMPARE.csv"), encoding="utf-8")))
keys = [tuple(r[:3]) for r in CMP[1:]]
for row in CMP[1:]:
    k = tuple(row[:3])
    n, p, o = stat(N, k), stat(P, k), stat(O, k)
    mine = [*k, row[3], *cell(n), *cell(p), pct(p, n), *cell(o), pct(n, o)]
    if mine != row:
        bad.append(("COMPARE", k, row, mine))
# NEEDLE.csv
for row in list(csv.DictReader(open(os.path.join(Q4, "NEEDLE.csv"), encoding="utf-8"))):
    k = ("needle_bench", "32k x3 depths", "found") if row["test"] == "32k" else ("needle_bench ladder", "8k/16k/32k x3 depths", "found")
    if VAL[row["load"]][k] != row["found"]:
        bad.append(("NEEDLE", row, VAL[row["load"]][k]))
# loads.csv: placement and load time
for row in csv.DictReader(open(os.path.join(Q4, "loads.csv"), encoding="utf-8")):
    v = VAL[row["load"]]
    for col, k in (("load_s", ("run", "load", "model load")), ("expert_slots", ("load", "benchmark load", "experts in VRAM")),
                   ("reserve_mib", ("load", "benchmark load", "VRAM reserve")), ("vram_free_mib_after_load", ("load", "benchmark load", "VRAM free after load"))):
        if str(v[k]) != row[col]:
            bad.append(("loads", row["load"], col, row[col], v[k]))
    if row["engine_starts_after_each_tool"].count(",1") != len(row["engine_starts_after_each_tool"].split(";")):
        bad.append(("engine starts", row["load"], row["engine_starts_after_each_tool"]))

# failed requests
for r in RUNS:
    R = RES[r]
    nf = sum(1 for q in R["chat"]["requests"] if not q["ok"]) + len(R.get("failures", [])) + R["clients"].get("errors", 0)
    if nf:
        bad.append(("failed requests", r, nf))

# ---- tables ---------------------------------------------------------------------------------------------------------
out = []
p = out.append
trows, tbad = [], []
for r in N:
    d = bdir(r)
    rows = sb_template_rows(os.path.join(d, "results.json"), f"Qwen4-35B-A3B UD-Q4_K_XL, poly.13, {r}")
    tbad += sb_check(rows, f"Qwen4-35B-A3B UD-Q4_K_XL, poly.13, {r}", os.path.join(d, "README.md"))
    trows += rows
template = TEMPLATE_HEAD + md_rows(trows)
if not readme_has(template):
    tbad.append("README.md does not carry the template Results table as written here")
orows = []
for r in P + O:
    d = bdir(r)
    lab = f"Qwen4-35B-A3B UD-Q4_K_XL, {'poly.12' if r[0] == 'P' else 'poly.13 older shard 1 (UNOFFICIAL)'}, {r}"
    rows = sb_template_rows(os.path.join(d, "results.json"), lab)
    tbad += sb_check(rows, lab, os.path.join(d, "README.md"))
    orows += rows

HEAD = [("strata_bench chat decode", (T, "chat", "decode median"), "tok/s"),
        ("strata_bench 4K prompt", (T, "prompt-4k", "prompt"), "tok/s"),
        ("strata_bench 16K prompt", (T, "prompt-16k", "prompt"), "tok/s"),
        ("strata_bench agent decode", (T, "agent", "decode"), "tok/s"),
        ("strata_bench 2-client total", (T, "2 clients", "total decode"), "tok/s"),
        ("polystrata.py short decode", (PB, "short", "decode"), "tok/s"),
        ("polystrata.py short TTFT", (PB, "short", "TTFT"), "s"),
        ("polystrata.py ~3K prefill", (PB, "long-2000", "prefill"), "tok/s"),
        ("polystrata.py ~3K decode", (PB, "long-2000", "decode"), "tok/s"),
        ("polystrata.py ~10K prefill", (PB, "long-8000", "prefill"), "tok/s"),
        ("polystrata.py ~10K decode", (PB, "long-8000", "decode"), "tok/s")]
f1 = lambda x: f"{x:,.1f}" if x >= 10 else f"{x:.2f}"
per = lambda runs, k: " / ".join(f1(float(VAL[r][k])) for r in runs if k in VAL[r])
headline = ["| Metric | poly.12 per load (P1 / P2) | poly.13 per load (N1 / N2 / N3) | poly.12 median | poly.13 median | Change | "
            "poly.13 older shard 1, UNOFFICIAL (O1 / O2) |",
            "| --- | --- | --- | ---: | ---: | ---: | --- |"]
for lab, k, u in HEAD:
    n, pp, o = stat(N, k), stat(P, k), stat(O, k)
    headline.append(f"| {lab} ({u}) | {per(P, k)} | {per(N, k)} | {f1(pp[0])} | {f1(n[0])} | {pct(pp, n)} | "
                    + (f"{per(O, k)} ({pct(n, o)})" if o else "not run") + " |")
if not readme_has(headline):
    tbad.append("README.md does not carry the headline table as written here")
PL = [("Experts in VRAM, of 10,496", ("load", "benchmark load", "experts in VRAM")),
      ("VRAM reserve, MiB", ("load", "benchmark load", "VRAM reserve")),
      ("VRAM free after load, MiB", ("load", "benchmark load", "VRAM free after load")),
      ("Desktop VRAM before load, MiB", ("load", "before load", "VRAM used (desktop)")),
      ("Peak card VRAM during the run, MiB", ("run", "whole run", "peak VRAM")),
      ("Model load, s", ("run", "load", "model load"))]
placement = ["| Per load | " + " | ".join(RUNS) + " |", "| --- | " + " | ".join("---:" for _ in RUNS) + " |"]
for lab, k in PL:
    placement.append(f"| {lab} | " + " | ".join(f"{VAL[r][k]:,}" if isinstance(VAL[r][k], int) else str(VAL[r][k]) for r in RUNS) + " |")
if not readme_has(placement):
    tbad.append("README.md does not carry the placement table as written here")
needle = ["| Load | needle 32K, depths 10/50/90 | ladder 8K/16K/32K x 10/50/90 |", "| --- | ---: | ---: |"]
for r in ("N1", "O1"):
    needle.append(f"| {r} | {VAL[r][('needle_bench', '32k x3 depths', 'found')]} | {VAL[r][('needle_bench ladder', '8k/16k/32k x3 depths', 'found')]} |")
if not readme_has(needle):
    tbad.append("README.md does not carry the needle table as written here")

p("#### Report-template Results table (strata_bench.py results.json), poly.13 official loads\n")
out.extend(template)
p("\n#### The same table for the poly.12 loads and the UNOFFICIAL older-shard loads\n")
out.extend(TEMPLATE_HEAD + md_rows(orows))
p("\n#### Headline: poly.12 against poly.13, per load and medians\n")
out.extend(headline)
p("\n#### Placement and memory per load\n")
out.extend(placement)
p("\n#### Needle\n")
out.extend(needle)
p("\n#### Every metric (COMPARE.csv, recomputed)\n")
p("| Tool | Case | Metric | Unit | poly.13 median (range, n) | poly.12 median (range, n) | Change | older shard, UNOFFICIAL (range, n) | vs poly.13 |")
p("| --- | --- | --- | --- | --- | --- | ---: | --- | ---: |")
for row in CMP[1:]:
    p(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} ({row[5]}, {row[6]}) | {row[7]} ({row[8]}, {row[9]}) | {row[10]} | "
      + (f"{row[11]} ({row[12]}, {row[13]}) | {row[14]} |" if row[11] else "not run | |"))

# ---- the three standard models (v2): Gemma 4 UD-Q4_K_M, Qwen3.6 UD-Q3_K_M, Tiel UD-Q3_K_XL ------------------------------
STD = [("gemma4-ud-q4_k_m", "Gemma 4 26B-A4B UD-Q4_K_M"), ("qwen36-ud-q3_k_m", "Qwen3.6-35B-A3B UD-Q3_K_M"),
       ("tiel-ud-q3_k_xl", "Tiel-Coder-35B-A3B UD-Q3_K_XL")]
SSUM = list(csv.DictReader(open(os.path.join(E, "STD-SUMMARY.csv"), encoding="utf-8")))
SCMP = list(csv.reader(open(os.path.join(E, "STD-COMPARE.csv"), encoding="utf-8")))
SLOADS = list(csv.DictReader(open(os.path.join(E, "STD-loads.csv"), encoding="utf-8")))
SVAL = {}
std_template, std_head = TEMPLATE_HEAD[:], ["| Model | Metric | poly.12 per load | poly.13 per load | poly.12 median | poly.13 median | Change |",
                                            "| --- | --- | --- | --- | ---: | ---: | ---: |"]
for key, title in STD:
    base = os.path.join(E, key)
    runs = sorted([r for r in os.listdir(base) if len(r) == 2 and r[0] in "NP" and r[1].isdigit()], key=lambda r: (int(r[1]), r[0] == "N"))
    for r in runs:
        SVAL[(key, r)], Rr = load_values(r, base)
        nf = sum(1 for q in Rr["chat"]["requests"] if not q["ok"]) + len(Rr.get("failures", [])) + Rr["clients"].get("errors", 0)
        if nf:
            bad.append(("failed requests", key, r, nf))
        if r[0] == "N":
            lab = f"{title}, poly.13, {r}"
            rows = sb_template_rows(os.path.join(bdir(r, base), "results.json"), lab)
            tbad += sb_check(rows, lab, os.path.join(bdir(r, base), "README.md"))
            std_template += md_rows(rows)
    Nn, Pp = [r for r in runs if r[0] == "N"], [r for r in runs if r[0] == "P"]
    def sstat(rr, k):
        xs = []
        for r in rr:
            try:
                xs.append(float(SVAL[(key, r)].get(k)))
            except (TypeError, ValueError):
                pass
        return (statistics.median(xs), min(xs), max(xs), len(xs)) if xs else None
    for row in SCMP[1:]:
        if row[0] != key:
            continue
        k = tuple(row[1:4]); n, pp = sstat(Nn, k), sstat(Pp, k)
        mine = [key, *k, row[4], *cell(n), *cell(pp), f"{(n[0] - pp[0]) / pp[0] * 100:+.1f}%" if n and pp and pp[0] else ""]
        if mine != row:
            bad.append(("STD-COMPARE", key, k, row, mine))
    for lab, k, u in HEAD:
        n, pp = sstat(Nn, k), sstat(Pp, k)
        if n and pp:
            std_head.append(f"| {title} | {lab} ({u}) | {' / '.join(f1(float(SVAL[(key, r)][k])) for r in Pp)} | "
                            f"{' / '.join(f1(float(SVAL[(key, r)][k])) for r in Nn)} | {f1(pp[0])} | {f1(n[0])} | {pct(pp, n)} |")
for row in SSUM:
    mine = SVAL.get((row["model"], row["load"]), {}).get((row["tool"], row["case"], row["metric"]))
    if mine is None and row["value"] == "":
        continue
    if mine is None or (str(mine) != row["value"] and not (isinstance(mine, (int, float)) and abs(float(row["value"]) - float(mine)) < 1e-9)):
        bad.append(("STD-SUMMARY", row["model"], row["load"], row["metric"], row["value"], mine))
if len([r for r in SSUM if r["value"] != ""]) != sum(len(v) for v in SVAL.values()):   # rows without a value: the tool's skipped 32K step
    bad.append(("STD-SUMMARY row count", len(SSUM), sum(len(v) for v in SVAL.values())))
for row in SLOADS:
    v = SVAL[(row["model"], row["load"])]
    for col, k in (("load_s", ("run", "load", "model load")), ("expert_slots", ("load", "benchmark load", "experts in VRAM")),
                   ("reserve_mib", ("load", "benchmark load", "VRAM reserve")), ("vram_free_mib_after_load", ("load", "benchmark load", "VRAM free after load"))):
        if str(v[k]) != row[col]:
            bad.append(("STD-loads", row["model"], row["load"], col, row[col], v[k]))
    if row["engine_starts_after_each_tool"].count(",1") != len(row["engine_starts_after_each_tool"].split(";")):
        bad.append(("STD engine starts", row["model"], row["load"]))
for row in csv.DictReader(open(os.path.join(E, "STD-NEEDLE.csv"), encoding="utf-8")):
    base = os.path.join(E, row["model"]) if row["load"] == "N1" else os.path.join(E, row["model"], "needle-check")
    got = []
    for f in ("needle.json", "ladder.json"):
        x = json.load(open(os.path.join(base, row["load"], "needle", f), encoding="utf-8"))
        got.append(f"{sum(1 for y in x if y['found'])}/{len(x)}")
    if got != [row["needle 32k x3 depths"], row["ladder 8k/16k/32k x3 depths"]]:
        bad.append(("STD-NEEDLE", row["model"], row["load"], got))
for blk, nm in ((std_template, "standard-model template table"), (std_head, "standard-model headline table")):
    if not readme_has(blk):
        tbad.append(f"README.md does not carry the {nm} as written here")
p("\n#### Standard models: report-template Results table (poly.13 loads)\n")
out.extend(std_template)
p("\n#### Standard models: poly.12 against poly.13, per load and medians\n")
out.extend(std_head)
p("\n#### Standard models: every metric (STD-COMPARE.csv, recomputed)\n")
p("| Model | Tool | Case | Metric | Unit | poly.13 median (range, n) | poly.12 median (range, n) | Change |")
p("| --- | --- | --- | --- | --- | --- | --- | ---: |")
for row in SCMP[1:]:
    p(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} ({row[6]}, {row[7]}) | {row[8]} ({row[9]}, {row[10]}) | {row[11]} |")
with open(os.path.join(E, "tables.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(out) + "\n")
print("data mismatches:", bad, file=sys.stderr)
print("table mismatches:", tbad, file=sys.stderr)
sys.exit(1 if (bad or tbad) else 0)
