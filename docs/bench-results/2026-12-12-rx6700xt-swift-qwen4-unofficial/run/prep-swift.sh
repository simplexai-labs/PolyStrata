#!/bin/bash
# UNOFFICIAL Swift-Qwen4 prep (no GPU): configs and profiles beside poly.13 setup's Qwen4 config.
set -eu
J=<job-dir>; S=<swift-dir>; P13=<poly13-dir>; T=$P13/upstream/terminal
M=$S/models/swift-qwen4-Q4_K_XL; F1=$M/Swift-Qwen4-35B-A3B-Q4_K_XL-00001-of-00002.gguf
mkdir -p $J/setup $S/packs/swift-qwen4-q4_k_xl
[ -f $F1 ] || { echo "shard 1 not verified"; exit 1; }
BP=$T/data/profiles/qwen4exp-40x256.prof   # the file setup.py copies into a new Qwen4 pack (builtin_profile)
echo "bundled profile: $BP"; [ -f "$BP" ]
# Swift's pack starts like a new Qwen4 pack from setup: a copy of the bundled profile
cp $BP $S/packs/swift-qwen4-q4_k_xl/expert-profile.txt
# Qwen4 baseline: a copy of the poly.13 pack profile as it is now, restored before each baseline load
cp $P13/data/packs/qwen4-ud-q4_k_xl/expert-profile.txt $J/setup/qwen4-baseline-profile-snapshot.txt
python3 - $T/strata-qwen4-ud-q4_k_xl.json $T/strata-swift-qwen4.json $T/strata-qwen4-baseline.json $F1 $S/packs/swift-qwen4-q4_k_xl/expert-profile.txt $J/setup/qwen4-baseline-profile.txt <<'PY'
import json, sys
src, swift, base, f1, sprof, bprof = sys.argv[1:7]
for out, model, prof, name, disp, log in (
        (swift, f1, sprof, "swift-qwen4-35b-a3b-q4_k_xl", "Swift-Qwen4-35B-A3B Q4_K_XL (UNOFFICIAL, not setup-pinned)", "strata-swift-qwen4.log"),
        (base, None, bprof, None, None, "strata-qwen4-baseline.log")):
    c = json.load(open(src)); a = c["args"]
    if model: a[a.index("--model") + 1] = model
    a[a.index("--expert-profile") + 1] = prof
    if name: c["model_name"] = name; c["display_name"] = disp
    c["log"] = c["log"].replace("strata-qwen4-ud-q4_k_xl.log", log)
    c["args_written"] = list(a)
    json.dump(c, open(out, "w"), indent=1)
PY
cp $J/setup/qwen4-baseline-profile-snapshot.txt $J/setup/qwen4-baseline-profile.txt
for n in swift-qwen4 qwen4-baseline; do
  sed "s#strata-qwen4-ud-q4_k_xl.json#strata-$n.json#" $T/run-qwen4-ud-q4_k_xl.sh > $T/run-$n.sh; chmod +x $T/run-$n.sh
  cp $T/strata-$n.json $T/run-$n.sh $J/setup/
  diff $T/strata-qwen4-ud-q4_k_xl.json $T/strata-$n.json > $J/setup/config-$n.diff || true
done
cp $T/strata-qwen4-ud-q4_k_xl.json $T/run-qwen4-ud-q4_k_xl.sh $J/setup/
sha256sum $BP $S/packs/swift-qwen4-q4_k_xl/expert-profile.txt $J/setup/qwen4-baseline-profile-snapshot.txt > $J/setup/profiles.sha256
# chat template: the one embedded in each GGUF against the pack's chat_template.jinja the server uses
python3 - $F1 $P13/data/models/qwen4-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf $(python3 -c "import json;print(json.load(open('$T/strata-qwen4-ud-q4_k_xl.json'))['tokenizer'])")/chat_template.jinja > $J/setup/chat-template-check.txt <<'PY'
import struct, sys, hashlib
def kv(path, want):
    f = open(path, "rb"); assert f.read(4) == b"GGUF"; ver, = struct.unpack("<I", f.read(4)); nt, nkv = struct.unpack("<QQ", f.read(16))
    rs = lambda: f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")
    SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    def val(t):
        if t == 8: return rs()
        if t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            if et == 8: [rs() for _ in range(n)]; return None
            f.seek(SZ[et] * n, 1); return None
        f.seek(SZ[t], 1); return None
    out = {}
    for _ in range(nkv):
        k = rs(); t, = struct.unpack("<I", f.read(4)); v = val(t)
        if k in want: out[k] = v
    return out
keys = {"tokenizer.chat_template", "general.name", "general.basename", "general.finetune", "general.architecture"}
sw, q4 = kv(sys.argv[1], keys), kv(sys.argv[2], keys); pack = open(sys.argv[3], encoding="utf-8").read()
h = lambda s: hashlib.sha256((s or "").encode()).hexdigest()[:16]
for k in sorted(keys - {"tokenizer.chat_template"}): print(f"{k}: swift={sw.get(k)!r} qwen4={q4.get(k)!r}")
print("template sha256[:16]: swift_gguf", h(sw.get("tokenizer.chat_template")), "qwen4_gguf", h(q4.get("tokenizer.chat_template")), "pack_jinja", h(pack))
print("swift_gguf == qwen4_gguf:", sw.get("tokenizer.chat_template") == q4.get("tokenizer.chat_template"))
print("swift_gguf == pack_jinja:", (sw.get("tokenizer.chat_template") or "").strip() == pack.strip())
PY
cat $J/setup/chat-template-check.txt; cat $J/setup/config-swift-qwen4.diff $J/setup/config-qwen4-baseline.diff
