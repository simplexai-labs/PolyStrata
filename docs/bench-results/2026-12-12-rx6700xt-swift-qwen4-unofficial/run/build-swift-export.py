"""build-swift-export.py - UNOFFICIAL export: Swift-Qwen4-35B-A3B Q4_K_XL against Qwen4-35B-A3B UD-Q4_K_XL on PolyStrata poly.13,
RX 6700 XT (run with python3 -I on <container> after the measured job). Scrubbed (paths, host names, addresses, names, unit names),
LF only, SHA256SUMS over every file. Derived tables are recomputed from the raw JSON here."""
import os, re, json, glob, csv, socket, hashlib, shutil, statistics, datetime
N = "swift-qwen4-unofficial-rx6700xt-20261212"
J = "<job-dir>"; R = J + "/results"; X = J + "/" + N
P13 = "<poly13-dir>"; S = "<swift-dir>"; P11 = "<path>"
MORNING = "<path>"
HOST = socket.gethostname(); USER = "f" + "iret"
SUBS = [(re.compile(r"192\.168\.\d+\.\d+"), "<lan-ip>"), (re.compile(r"\b10\.\d+\.\d+\.\d+\b"), "<ip>"), (re.compile(re.escape(HOST)), "<host>"),
        (re.compile(re.escape(P13) + r"/upstream"), "<poly13-checkout>"), (re.compile(re.escape(P13) + r"/data"), "<poly13-data>"), (re.compile(re.escape(P13)), "<poly13-dir>"),
        (re.compile(re.escape(S)), "<swift-dir>"), (re.compile(re.escape(P11) + r"/data/models/qwen4-UD-Q4_K_XL"), "<qwen4-shard2-dir>"),
        (re.compile(re.escape(J)), "<job-dir>"),
        (re.compile(r"/opt/[A-Za-z0-9._/-]+"), "<path>"), (re.compile(r"<path>[A-Za-z0-9._/-]*"), "<path>"), (re.compile(r"<path>[A-Za-z0-9._/-]*"), "<path>"),
        (re.compile(r"polystrata-qwen(4|36)(\.service)?"), "<production-service>"),
        (re.compile(r"\b(<bench-unit>|<bench-unit>|<bench-unit>)(\.service)?"), "<bench-unit>"),
        (re.compile(r"\b[Cc][Tt] ?1[0-4][0-9]\b"), "<container>"), (re.compile(r"(?i)host[ -]?(six|[0-9])\b"), "<host>"), (re.compile(r"\b" + USER + r"\b"), "<user>"),
        (re.compile(r"\b(S" + "onny|F" + "oreman)\b"), "<role>")]
def clean(s):
    for r, t in SUBS: s = r.sub(t, s)
    return s.replace("\r\n", "\n").replace("\r", "\n")
def rd(p):
    try: return open(p, errors="replace").read()
    except OSError: return ""
def put(src, dst, text=None):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if text is None:
        b = open(src, "rb").read()
        if b"\0" in b[:4096]: return
        text = b.decode("utf-8", "replace")
    open(dst, "w", encoding="utf-8", newline="\n").write(clean(text))
def writecsv(h, rows, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(h); w.writerows([[clean(str(x)) for x in r] for r in rows])
def med(v):
    v = [x for x in v if x is not None]; return statistics.median(v) if v else None
f1 = lambda v, d=1: "" if v is None else f"{v:.{d}f}"
def bres(d):
    f = sorted(glob.glob(d + "/*/results.json")); return f[0] if f else ""

shutil.rmtree(X, ignore_errors=True); os.makedirs(X)
# raw results, scrubbed; the download log keeps only its status lines (curl's progress meter dropped)
for root, _, fs in os.walk(R):
    for f in fs:
        p = os.path.join(root, f); rel = os.path.relpath(p, R)
        if f == "swift-profile-snapshot.txt": rel = rel  # expert counts, kept
        put(p, X + "/results/" + rel)

# SUMMARY: Swift (this run, #452 columns) beside the morning's official Qwen4 row
def brows(p):
    R_ = json.load(open(p))["results"]
    o = {"chat_decode": R_["chat"]["decode_tps"]["median"], "agent_decode": R_["agent"]["turn_decode_tps"]["median"], "clients_total": R_["clients"]["total_tps"]["median"]}
    for k, v in R_["prompts"].items():
        if v.get("prompt_tps"): o[f"prompt_{k}"] = v["prompt_tps"]["median"]
    return o
rows = {}
for kind in ("default", "24000"):
    for f in sorted(glob.glob(f"{R}/swift/A/A-{kind}-run*.json")):
        for r in json.load(open(f))["runs"]:
            rows.setdefault(r["prompt"] if r["prompt"] != "long-24000" else "24000", []).append(r)
g = lambda k, fld: med([r[fld] for r in rows.get(k, [])])
accs = [r["mtp_acceptance"] for rs in rows.values() for r in rs if r.get("mtp_acceptance") is not None]
B = json.load(open(bres(R + "/swift/B/B-official")))["results"]
bfail = sum(1 for q in B["chat"]["requests"] if not q["ok"]) + len(B["failures"]) + B["clients"]["errors"]
mh = list(csv.DictReader(open(MORNING + "/SUMMARY.csv"))); q4 = next(r for r in mh if r["config"] == "qwen4-ud-q4_k_xl")
H = ["config", "model_name", "run", "A_short_decode", "A_3K_prefill", "A_10K_prefill", "A_31K_prefill", "A_31K_ttft_s", "A_31K_decode", "A_mtp_acceptance_median",
     "B_chat_decode", "B_4K_prompt", "B_16K_prompt", "B_agent_first_token_s", "B_agent_decode", "B_2clients_total", "B_failed_requests"]
sw = ["swift-qwen4-q4_k_xl", "swift-qwen4-35b-a3b-q4_k_xl", "this run (UNOFFICIAL, 7 loads)", f1(g("short", "decode_tok_s")), f1(g("long-2000", "prefill_tok_s")),
      f1(g("long-8000", "prefill_tok_s")), f1(g("24000", "prefill_tok_s")), f1(g("24000", "ttft_s")), f1(g("24000", "decode_tok_s")), f1(med(accs), 3),
      f1(B["chat"]["decode_tps"]["median"], 2), f1(B["prompts"]["4K"]["prompt_tps"]["median"], 2), f1(B["prompts"]["16K"]["prompt_tps"]["median"], 2),
      f1(B["agent"]["turn_ttft_s"]["median"], 2), f1(B["agent"]["turn_decode_tps"]["median"], 2), f1(B["clients"]["total_tps"]["median"], 2), bfail]
writecsv(H, [sw, [q4["config"], q4["model_name"], "poly13-official-rx6700xt-20261212 (same day, official, 7 loads)"] + [q4[k] for k in H[3:]]], X + "/SUMMARY.csv")

# COMPARE: same-session strata_bench pairs, Qwen4 (baseline config copy) then Swift, each from its own profile snapshot
c = R + "/swift-vs-qwen4/B"; pairs = sorted({int(m) for m in re.findall(r"pair(\d+)", " ".join(os.listdir(c)))})
Q = [brows(bres(f"{c}/Q4-pair{k}")) for k in pairs]; W = [brows(bres(f"{c}/SW-pair{k}")) for k in pairs]
cmp = []
for k in W[0]:
    a = [r[k] for r in Q]; b = [r[k] for r in W]; ma, mb = med(a), med(b)
    cmp.append([k, len(pairs), " / ".join(f1(x) for x in a), " / ".join(f1(x) for x in b), f1(ma), f1(mb), f"{100*(mb/ma-1):+.1f}%"])
writecsv(["strata_bench_metric", "pairs", "qwen4_per_load", "swift_per_load", "qwen4_median", "swift_median", "swift_vs_qwen4"], cmp, X + "/COMPARE-swift-qwen4.csv")

# NEEDLE
nrows = []
for m in ("swift", "qwen4"):
    for kind in ("needle", "ladder"):
        for r in json.load(open(f"{R}/context/needle/{m}-{kind}.json")):
            nrows.append([m, kind, r["length"], r["depth"], "FOUND" if r["found"] else "MISSED", r["prompt_tokens"], r["seconds"]])
writecsv(["model", "run", "length", "depth_pct", "result", "prompt_tokens", "seconds"], nrows, X + "/NEEDLE.csv")

# QUALITY: per prompt, both models; plus the engine's own thinking count from the journal ("thinking: N of budget")
qj = {m: json.load(open(f"{R}/quality/quality/{m}.json")) for m in ("swift", "qwen4")}
qrows = []
for i, (a, b) in enumerate(zip(qj["swift"]["rows"], qj["qwen4"]["rows"])):
    assert a["id"] == b["id"]
    qrows.append([a["id"], a["kind"], a.get("correct"), a.get("thinking_tokens"), a.get("completion_tokens"), a.get("finish_reason"),
                  b.get("correct"), b.get("thinking_tokens"), b.get("completion_tokens"), b.get("finish_reason")])
tot = lambda m, k: sum(r.get(k) or 0 for r in qj[m]["rows"])
qrows.append(["TOTAL", "", f"{sum(1 for r in qj['swift']['rows'] if r.get('correct'))}/10", tot("swift", "thinking_tokens"), tot("swift", "completion_tokens"), "",
              f"{sum(1 for r in qj['qwen4']['rows'] if r.get('correct'))}/10", tot("qwen4", "thinking_tokens"), tot("qwen4", "completion_tokens"), ""])
writecsv(["id", "kind", "swift_correct", "swift_thinking_tokens", "swift_completion_tokens", "swift_finish", "qwen4_correct", "qwen4_thinking_tokens",
          "qwen4_completion_tokens", "qwen4_finish"], qrows, X + "/QUALITY.csv")
# LOADLINES: engine start and placement per load, from the engine logs
ll = []
for f in ("engine-swift.log", "engine-qwen4-baseline.log"):
    ll.append(f"== {f}")
    ll += [l for l in rd(R + "/" + f).splitlines() if re.search(r"engine started:|loaded in|routed experts", l)]
put(None, X + "/LOADLINES.txt", "\n".join(ll) + "\n")

# PACKAGE / model files, setup and run files
put(None, X + "/MODEL-FILES.txt", rd(J + "/MODEL-FILES.txt"))
for f in sorted(glob.glob(J + "/setup/*")):
    if os.path.isfile(f): put(f, X + "/setup/" + os.path.basename(f))
for f in ("prep-swift.sh", "run-swift.sh", "build-swift-export.py", "run-swift.log"):
    if os.path.exists(J + "/" + f): put(J + "/" + f, X + "/run/" + f)
put(None, X + "/run/download.log", "\n".join(l for l in rd(J + "/download.log").replace("\r", "\n").splitlines()
                                             if l.strip() and not re.match(r"^\s*\d+\s+[\d.]+[GMk]?\s+\d+", l) and "Dload" not in l) + "\n")
for f in sorted(glob.glob(J + "/quality/*")): put(f, X + "/run/quality/" + os.path.basename(f))
for f in ("README.md", "ENV.txt"):
    if os.path.exists(J + "/" + f): put(J + "/" + f, X + "/" + f)
put(None, X + "/FAILURES.txt", ("failures:\n" + rd(R + "/FAILURES-raw.txt")) if rd(R + "/FAILURES-raw.txt").strip() else
    "failures: 0\nNo load failed, no stop rule fired, every tool exited 0. Nothing was rerun.\n")
lines = []
for root, _, fs in os.walk(X):
    for f in sorted(fs):
        p = os.path.join(root, f); rel = os.path.relpath(p, X)
        if rel != "SHA256SUMS": lines.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {rel}")
open(X + "/SHA256SUMS", "w", newline="\n").write("\n".join(sorted(lines, key=lambda l: l[66:])) + "\n")
print(f"export {N}: {len(lines)} files")
