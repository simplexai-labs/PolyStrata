"""UNOFFICIAL quick quality + thinking-token check (Swift-Qwen4 vs Qwen4), thinking ON.

10 public prompts: GSM8K test rows 0-4 and HumanEval tasks 0-4 (HF datasets-server rows saved beside this file).
Same request for both models: reasoning_effort "high", temperature 0.6, top_p 0.95, top_k 20, max_tokens 4096.
Thinking tokens = tokens of reasoning_content, counted by the server's own /v1/messages/count_tokens
(the count for a user message with that text minus the count for an empty one; +-1 at the edges).
GSM8K: correct when the number after "####" (else the last number) in the answer equals the reference.
HumanEval: correct when the answer's last ```python block + the dataset's test + check(entry_point) exits 0
(run as user nobody, 10 s timeout, isolated python).
Usage: python3 -I quality.py URL MODEL QDIR OUTPREFIX
"""
import json, re, subprocess, sys, tempfile, time, os, urllib.request

URL, MODEL, QD, OUT = sys.argv[1:5]
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
MAX_TOKENS = 4096
CAP_S = 14 * 60   # per-model wall cap, so both models together stay under 30 min


def post(path, body, timeout=900):
    r = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.load(f)


def ntok(text):
    c = lambda t: post("/v1/messages/count_tokens", {"model": MODEL, "max_tokens": 1, "messages": [{"role": "user", "content": t}]})["input_tokens"]
    return c(text) - c("") if text else 0


g = json.load(open(f"{QD}/gsm8k-test-0-5.json"))["rows"]
h = json.load(open(f"{QD}/humaneval-test-0-5.json"))["rows"]
items = [{"id": f"gsm8k-test-{r['row_idx']}", "kind": "math", "ref": r["row"]["answer"].split("####")[-1].strip().replace(",", ""),
          "prompt": r["row"]["question"] + "\n\nSolve it. End with the final answer alone on the last line, as: #### <number>"} for r in g]
items += [{"id": r["row"]["task_id"], "kind": "code", "entry": r["row"]["entry_point"], "test": r["row"]["test"], "src": r["row"]["prompt"],
           "prompt": "Complete this Python function. Reply with the whole function (imports included) in one ```python code block.\n\n```python\n"
                     + r["row"]["prompt"] + "```"} for r in h]


def grade_math(ans, ref):
    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", ans) or re.findall(r"-?[\d,]*\.?\d+", ans)
    if not m: return False, ""
    got = m[-1].replace(",", "")
    try: return abs(float(got) - float(ref)) < 1e-6, got
    except ValueError: return False, got


def grade_code(ans, it):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", ans, re.S)
    if not blocks: return False, "no code block"
    code = blocks[-1]
    if f"def {it['entry']}" not in code: code = it["src"] + code
    prog = code + "\n\n" + it["test"] + f"\n\ncheck({it['entry']})\n"
    d = tempfile.mkdtemp(prefix="heq-"); os.chmod(d, 0o755); p = os.path.join(d, "t.py")
    open(p, "w").write(prog); os.chmod(p, 0o644)
    try:
        r = subprocess.run(["runuser", "-u", "nobody", "--", "timeout", "10", "python3", "-I", p], capture_output=True, text=True, cwd=d)
        ok, note = r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1][:200]
    finally:
        subprocess.run(["rm", "-rf", d])
    return ok, note


if MODEL == "--selftest":   # grade the datasets' own reference answers (no server): all must pass
    for r, it in zip(g, items[:5]): print(it["id"], grade_math("work...\n#### " + r["row"]["answer"].split("####")[-1].strip(), it["ref"]))
    for r, it in zip(h, items[5:]): print(it["id"], grade_code("```python\n" + r["row"]["prompt"] + r["row"]["canonical_solution"] + "```", it))
    print(items[5]["id"], "wrong body ->", grade_code("```python\ndef has_close_elements(n, t):\n    return False\n```", items[5]))
    sys.exit(0)

rows, t0 = [], time.time()
for it in items:
    if time.time() - t0 > CAP_S:
        rows.append({"id": it["id"], "kind": it["kind"], "status": "not run (time cap)"}); continue
    body = {"model": MODEL, "messages": [{"role": "user", "content": it["prompt"]}], "max_tokens": MAX_TOKENS,
            "reasoning_effort": "high", "stream": False, **SAMPLING}
    s = time.time(); j = post("/v1/chat/completions", body); el = time.time() - s
    msg = j["choices"][0]["message"]; ans = msg.get("content") or ""; rsn = msg.get("reasoning_content") or ""
    ok, note = grade_math(ans, it["ref"]) if it["kind"] == "math" else grade_code(ans, it)
    rows.append({"id": it["id"], "kind": it["kind"], "status": "run", "correct": ok, "note": note, "ref": it.get("ref", ""),
                 "finish_reason": j["choices"][0].get("finish_reason"), "completion_tokens": j.get("usage", {}).get("completion_tokens"),
                 "thinking_tokens": ntok(rsn), "answer_tokens": ntok(ans), "seconds": round(el, 1),
                 "request": body, "reasoning_content": rsn, "content": ans})
    r = rows[-1]; print(f"{r['id']}: {'OK ' if ok else 'BAD'} think {r['thinking_tokens']} answer {r['answer_tokens']} total {r['completion_tokens']} {r['finish_reason']} {el:.0f}s {note}", flush=True)
json.dump({"model": MODEL, "sampling": SAMPLING, "max_tokens": MAX_TOKENS, "reasoning_effort": "high", "rows": rows}, open(OUT + ".json", "w"), indent=1)
with open(OUT + ".csv", "w") as f:
    f.write("id,kind,status,correct,thinking_tokens,answer_tokens,completion_tokens,finish_reason,seconds,extracted_or_note\n")
    for r in rows:
        f.write(",".join(str(r.get(k, "")).replace(",", ";") for k in ("id", "kind", "status", "correct", "thinking_tokens", "answer_tokens",
                                                                       "completion_tokens", "finish_reason", "seconds", "note")) + "\n")
run = [r for r in rows if r["status"] == "run"]
print(f"correct {sum(r['correct'] for r in run)}/{len(run)}; thinking tokens total {sum(r['thinking_tokens'] for r in run)}")
