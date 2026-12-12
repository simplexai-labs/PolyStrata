#!/bin/bash
# UNOFFICIAL: Swift-Qwen4-35B-A3B Q4_K_XL (ukisai, HF 660ec6cb) on PolyStrata poly.13, RX 6700 XT (gfx1031), Bench mode.
# Brief: owner via coordinator 2026-12-12 (task_a6f4196898ad). Not setup-pinned. Production stopped at start, NOT restored here.
# Config: poly.13 setup's Qwen4 UD-Q4_K_XL config with only --model, model_name/display_name, log and the expert-profile path changed
#   (Swift gets its own pack profile, started from the bundled qwen4exp-40x256.prof as setup does for a new Qwen4 pack).
# 1 speed: #452 method on Swift (polystrata.py benchmark x3 + x3 --prompt-tokens 24000; strata_bench --runs 3 --clients 2 --long),
#   fresh load each (7 loads); then strata_bench pairs Qwen4 (baseline, profile snapshot) / Swift (profile snapshot);
#   worst gap > 5% -> two more pairs.
# 2 context: one fresh load per model: needle_bench 32k at 10/50/90, then the ladder 8k,16k,32k at 10/50/90
#   (48k and 60k do not fit the 32K setup context).
# 3 quality: one fresh load per model: quality.py (10 public prompts, thinking ON, same sampling).
# Stop rules as in run-p13.sh. Tool timeouts are hang guards only.
set -u
J=<job-dir>; R=$J/results; U=<bench-unit>
P13=<poly13-dir>; T=$P13/upstream/terminal
SPROF=<swift-dir>/packs/swift-qwen4-q4_k_xl/expert-profile.txt; BPROF=$J/setup/qwen4-baseline-profile.txt
SNAPQ=$J/setup/qwen4-baseline-profile-snapshot.txt
export PYTHONDONTWRITEBYTECODE=1
mkdir -p $R; touch $R/FAILURES-raw.txt
log() { echo "$* $(date -u +%T)"; }
fail() { echo "$(date -u +%T) $1" >> $R/FAILURES-raw.txt; log "$1"; }

watch_on() { local d=$1; rm -f $d/.stoprule
  ( while sleep 5; do m=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
      t=$(cat /sys/class/drm/card0/device/hwmon/hwmon*/temp2_input 2>/dev/null | head -1); fr=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
      echo "$(date -u +%T) memavail_mib=$m junction_mC=$t disk_free_g=$fr" >> $d/watch.txt
      r=""; [ "$m" -lt 4096 ] && r="MemAvailable $m MiB < 4096"; [ -n "$t" ] && [ "$t" -ge 105000 ] && r="junction $t mC >= 105 C"; [ "$fr" -lt 15 ] && r="disk free ${fr}G < 15G"
      [ -n "$r" ] && { echo "$(date -u +%T) $r" > $d/.stoprule; systemctl stop $U 2>/dev/null; break; }; done ) & WP=$!
  ( while sleep 2; do echo "$(date -u +%T) $(cat /sys/class/drm/card0/device/mem_info_vram_used)" >> $d/vram.txt; done ) & VP=$!; }
watch_off() { kill $WP $VP 2>/dev/null; wait $WP $VP 2>/dev/null; }

start() { local run=$1 home=$2; systemctl stop $U 2>/dev/null; sleep 2
  systemd-run -q --unit $U -p MemoryMax=50G -p MemorySwapMax=0 -p Restart=no -p Environment=PYTHONDONTWRITEBYTECODE=1 -p Environment=HOME=$home $run
  for i in $(seq 1 300); do curl -s -m 3 http://127.0.0.1:8099/health | grep -q '"loaded": true' && return 0; systemctl is-active -q $U || return 1; sleep 2; done; return 1; }
stopit() { local d=$1 n=$2; INV=$(systemctl show -p InvocationID --value $U); systemctl stop $U 2>/dev/null
  journalctl _SYSTEMD_INVOCATION_ID=$INV -o short-iso --no-pager > $d/journal/load$n.txt 2>/dev/null; }
errscan() { local d=$1 n=$2; grep -i -E "out of memory|hipError|HIP error|segmentation|core dumped|oom-kill|illegal|abort" $d/journal/load$n.txt 2>/dev/null | grep -v -i "no out of memory" | head -5; }
met() { curl -s -m 10 http://127.0.0.1:8099/metrics > $1/metrics/load$2-$3.json; }

# oneload DIR N LABEL RUNSCRIPT KIND(A-default|A-24000|B|needle|quality) MODELNAME -> 0 ok, 1 stop rule
oneload() { local d=$1 n=$2 L=$3 run=$4 kind=$5 name=$6 home=$P13/home rc
  mkdir -p $d/A $d/B $d/needle $d/quality $d/metrics $d/journal; log "== $(basename $d) load $n $L start"; echo "$n,$L,$(date -u +%FT%TZ)" >> $d/loads-start.csv
  watch_on $d
  if ! start $run $home; then fail "FAILED $(basename $d) load $n ($L): server did not reach loaded (stop rule)"; stopit $d $n; watch_off; return 1; fi
  curl -s -m 5 http://127.0.0.1:8099/health > $d/metrics/load$n-health.json; met $d $n before
  case $kind in
    A-default) (cd $T && timeout 1800 .venv/bin/python -u polystrata.py benchmark --model $name --port 8099 --json $d/A/$L.json) > $d/A/$L.txt 2>&1; rc=$?;;
    A-24000)   (cd $T && timeout 1800 .venv/bin/python -u polystrata.py benchmark --model $name --port 8099 --prompt-tokens 24000 --json $d/A/$L.json) > $d/A/$L.txt 2>&1; rc=$?;;
    B) mkdir -p $d/B/$L; (cd $T && timeout 5400 .venv/bin/python -u tools/strata_bench.py --url http://127.0.0.1:8099 --runs 3 --clients 2 --long --out $d/B/$L) > $d/B/$L/strata_bench.txt 2>&1; rc=$?;;
    needle) (cd $T && timeout 1800 .venv/bin/python -u tools/needle_bench.py --url http://127.0.0.1:8099 --out $d/needle/$L-needle.json) > $d/needle/$L-needle.txt 2>&1; rc=$?
            # needle_bench exits 1 when a needle is missed: a result, not a failure, so the ladder always runs (exit 124 = hang guard)
            [ $rc != 124 ] && { (cd $T && timeout 2700 .venv/bin/python -u tools/needle_bench.py --url http://127.0.0.1:8099 --lengths 8k,16k,32k --depths 10,50,90 --out $d/needle/$L-ladder.json) > $d/needle/$L-ladder.txt 2>&1; r2=$?; [ $r2 = 124 ] && rc=124; [ $rc = 0 ] && rc=$r2; };;
    quality) timeout 1200 python3 -I $J/quality/quality.py http://127.0.0.1:8099 $name $J/quality $d/quality/$L > $d/quality/$L.txt 2>&1; rc=$?;;
  esac
  log "$L exit $rc"; echo "$n,$L,$rc,$(date -u +%FT%TZ)" >> $d/tools-index.csv
  [ $rc = 124 ] && fail "TIMEOUT $(basename $d) load $n ($L) (tool stopped; recorded)"
  [ $rc != 0 ] && [ $rc != 124 ] && fail "NOTE $(basename $d) load $n ($L): tool exit $rc"
  local alive=1; curl -s -m 5 http://127.0.0.1:8099/health | grep -q '"loaded": true' || alive=0
  met $d $n after; stopit $d $n; watch_off
  local e; e=$(errscan $d $n); [ -n "$e" ] && { echo "$e" > $d/error-scan-load$n.txt; fail "FAILED $(basename $d) load $n ($L): OOM/HIP/crash line (stop rule; see error-scan-load$n.txt)"; return 1; }
  [ -f $d/.stoprule ] && { fail "FAILED $(basename $d) load $n ($L): $(cat $d/.stoprule) (stop rule)"; return 1; }
  [ $alive = 0 ] && { fail "FAILED $(basename $d) load $n ($L): server not loaded after the tool (crash) (stop rule)"; return 1; }
  return 0; }

bres() { ls $1/*/results.json 2>/dev/null | head -1; }
bdiff() { python3 - "$@" <<'PY'
import json,sys
def rows(p):
    R=json.load(open(p))["results"]; o={"chat_decode":R["chat"]["decode_tps"]["median"],"agent_decode":R["agent"]["turn_decode_tps"]["median"],"clients_total":R["clients"]["total_tps"]["median"]}
    for k,v in R["prompts"].items():
        if v.get("prompt_tps"): o[f"prompt_{k}"]=v["prompt_tps"]["median"]
    return o
a,b=rows(sys.argv[1]),rows(sys.argv[2]); worst=0
for k in a:
    if k in b and a[k] and b[k]: d=(b[k]-a[k])/a[k]*100; worst=max(worst,abs(d)); print(f"{k}: qwen4 {a[k]:.1f} swift {b[k]:.1f} {d:+.1f}%")
print(f"WORST {worst:.1f}")
PY
}

SN=swift-qwen4-35b-a3b-q4_k_xl; QN=qwen4-35b-a3b-ud-q4_k_xl
RS=$T/run-swift-qwen4.sh; RQ=$T/run-qwen4-baseline.sh
log "== job start (UNOFFICIAL Swift-Qwen4)"
systemctl is-active -q <production-service> && { systemctl stop <production-service>; log "== production <production-service> stopped"; }
ok=1
# 1 speed, Swift, 7 loads
d=$R/swift; mkdir -p $d/setup; cp $J/setup/* $d/setup/ 2>/dev/null; sha256sum $SPROF > $d/setup/profile-at-start.sha256
n=0; for set in default 24000; do for k in 1 2 3; do n=$((n+1)); [ $ok = 1 ] || continue
  oneload $d $n A-$set-run$k $RS A-$set $SN || ok=0; done; done
[ $ok = 1 ] && { oneload $d 7 B-official $RS B $SN || ok=0; }
cp $T/strata-swift-qwen4.log $d/engine.log 2>/dev/null
# 1b pairs: Qwen4 baseline then Swift, each from its own profile snapshot
c=$R/swift-vs-qwen4; mkdir -p $c; SNAPS=$c/swift-profile-snapshot.txt; cp $SPROF $SNAPS; sha256sum $SNAPS $SNAPQ > $c/profile-snapshots.sha256
m=0; pair=0; worst=0
pairrun() { pair=$((pair+1))
  cp $SNAPQ $BPROF; m=$((m+1)); oneload $c $m Q4-pair$pair $RQ B $QN || return 1
  cp $SNAPS $SPROF; m=$((m+1)); oneload $c $m SW-pair$pair $RS B $SN || return 1
  bdiff $(bres $c/B/Q4-pair$pair) $(bres $c/B/SW-pair$pair) > $c/diff-pair$pair.txt; cat $c/diff-pair$pair.txt
  worst=$(tail -1 $c/diff-pair$pair.txt | awk '{print $2}'); return 0; }
if [ $ok = 1 ]; then
  pairrun || ok=0
  if [ $ok = 1 ] && python3 -c "import sys;sys.exit(0 if float('${worst:-0}')>5 else 1)"; then log "pair 1 worst gap $worst% > 5%: two more pairs"; pairrun && pairrun || ok=0; fi
fi
# 2 context
x=$R/context; mkdir -p $x
if [ $ok = 1 ]; then
  cp $SNAPS $SPROF; oneload $x 1 swift $RS needle $SN || ok=0
  cp $SNAPQ $BPROF; [ $ok = 1 ] && { oneload $x 2 qwen4 $RQ needle $QN || ok=0; }
fi
# 3 quality, thinking ON
q=$R/quality; mkdir -p $q
if [ $ok = 1 ]; then
  cp $SNAPS $SPROF; oneload $q 1 swift $RS quality $SN || ok=0
  cp $SNAPQ $BPROF; [ $ok = 1 ] && { oneload $q 2 qwen4 $RQ quality $QN || ok=0; }
fi
cp $T/strata-swift-qwen4.log $R/engine-swift.log 2>/dev/null; cp $T/strata-qwen4-baseline.log $R/engine-qwen4-baseline.log 2>/dev/null
systemctl stop $U 2>/dev/null
log "== all done ok=$ok (production NOT restored; Bench mode)"
