# Attempt 2 (03:3x CST): attempt 1 stopped after N1 load, case-insensitive variable clashes ($tools/$TOOLS, $r/$R, $d/$D) fixed; results-attempt1 kept.
# poly.13 official benchmark on the RTX 3060 (coordinator handoff msg_606772ad72f1, owner; apps closed per msg_503e5a880252). Method of the poly.12 runs (#522):
# fresh load each, card check, strata_bench --clients 2 --long, needle 32K x3 + ladder 8k/16k/32k (N1, O1), polystrata.py benchmark (N, P).
# Loads, in order N1 O1 P1 N2 O2 P2 N3:
#   N = poly.13 official config as setup.py wrote it (unedited; new shard 1 df7f699d, shard 2 unchanged)
#   O = UNOFFICIAL, labelled: poly.13 official args but the OLD shard 1 (Dec 3 copy, its own folder with its shard 2), own profile copy; separates engine from weights.
#       No polystrata.py benchmark for O (it would load the terminal folder's official config).
#   P = poly.12 official config (same-conditions baseline; poly.12 profile from the 3-way snapshot, current profile backed up and put back at the end).
# Per load: console idle, GPU free (no compute app, util < 10 %), GPU < 50 C, desktop VRAM before load recorded, profile restored from its snapshot,
# exactly one "engine started" per load after each tool. Stop rules: 10-min tool limit, crash/OOM/CUDA/garbage, MemAvailable < 4 GiB, GPU > 85 C for 60 s, console input.
. <job>\scripts\common.ps1
$DL=[datetime]'2026-12-12T07:00:00'
$RES="$J\results"; if(Test-Path "$RES\N1"){ Rename-Item $RES "results-attempt-$(Get-Date -Format HHmmss)" }; New-Item -ItemType Directory -Force "$RES\snapshots","$J\configs" | Out-Null
$URL='http://127.0.0.1:8099'
$P12T='<poly12>\terminal'; $P12PROF='<poly12-data>\packs\qwen4-ud-q4_k_xl\expert-profile.txt'
$P12SNAP='<job12>\results\3way\snapshots\poly12-expert-profile.txt'
$N_CFG="$PT\strata-qwen4-ud-q4_k_xl.json"; $N_PROF="$D\packs\qwen4-ud-q4_k_xl\expert-profile.txt"
$O_CFG="$J\configs\strata-qwen4-ud-q4_k_xl-OLDSHARD.json"; $O_PROF="$J\configs\oldshard-expert-profile.txt"
function Fail($m){ Log $m; Add-Content "$RES\FAILURES-raw.txt" "$(Get-Date -Format s) $m" }
function Get-Health { try { Invoke-RestMethod "$URL/health" -TimeoutSec 5 } catch { $null } }
function Get-Page($p){ try { (Invoke-WebRequest "$URL$p" -UseBasicParsing -TimeoutSec 20).Content } catch { "ERROR $($_.Exception.Message)" } }

# snapshots (once)
if(-not (Test-Path "$RES\snapshots\poly13-expert-profile.txt")){ Copy-Item $N_PROF "$RES\snapshots\poly13-expert-profile.txt" }
if(-not (Test-Path "$RES\snapshots\poly12-profile-before-job.txt")){ Copy-Item $P12PROF "$RES\snapshots\poly12-profile-before-job.txt" }
Copy-Item $P12SNAP "$RES\snapshots\poly12-3way-snapshot.txt" -Force
Get-ChildItem "$RES\snapshots" -File -Filter *.txt | ? Name -ne 'SHA256.txt' | % { "$((Get-FileHash $_.FullName).Hash.ToLower())  $($_.Name)" } | Set-Content "$RES\snapshots\SHA256.txt"
"setup seed terminal\data\profiles\qwen4exp-40x256.prof: $((Get-FileHash "$PT\data\profiles\qwen4exp-40x256.prof" -EA 0).Hash.ToLower()); engine-poly\profiles copy: $((Get-FileHash "$PT\engine-poly\profiles\qwen4exp-40x256.prof" -EA 0).Hash.ToLower())" | Add-Content "$RES\snapshots\SHA256.txt"
Log "snapshots: $((Get-Content $RES\snapshots\SHA256.txt) -join ' | ')"
# O config: the official config with only the model path changed (old shard 1 + its own shard 2 in the Dec 3 folder), own profile and log
$ocfg=Get-Content $N_CFG -Raw | ConvertFrom-Json
$ocfg.args[1]='<qwen4-models>\models\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
$i=[array]::IndexOf($ocfg.args,'--expert-profile'); $ocfg.args[$i+1]=$O_PROF
$ocfg.log="$J\configs\strata-qwen4-oldshard.log"; $ocfg.display_name='Qwen4-35B-A3B UD-Q4_K_XL OLD shard 1 (UNOFFICIAL)'
[IO.File]::WriteAllText($O_CFG, ($ocfg | ConvertTo-Json -Depth 5), (New-Object Text.UTF8Encoding $false))
Log "O config args: $($ocfg.args -join ' ')"
$CFGS=@{
  N=@{ pt=$PT; cfg=$N_CFG; prof=$N_PROF; snap="$RES\snapshots\poly13-expert-profile.txt"; label='poly.13 official config (setup.py unedited; new shard 1 df7f699d)'; tools='strata_bench','needle','needle-ladder','polystrata-benchmark' };
  O=@{ pt=$PT; cfg=$O_CFG; prof=$O_PROF; snap="$RES\snapshots\poly13-expert-profile.txt"; label='UNOFFICIAL: poly.13 official args with the OLD shard 1 (Dec 3, pre-MTP-update)'; tools='strata_bench','needle','needle-ladder' };
  P=@{ pt=$P12T; cfg="$P12T\strata-qwen4-ud-q4_k_xl.json"; prof=$P12PROF; snap="$RES\snapshots\poly12-3way-snapshot.txt"; label='poly.12 official config (same-conditions baseline)'; tools='strata_bench','polystrata-benchmark' }
}
$ORDER='N1','O1','P1','N2','O2','P2','N3'
$TOOLDEFS=@{
  'strata_bench'=@{ o='A\strata_bench.txt'; a={ param($rd) @('-u','tools\strata_bench.py','--url',$URL,'--clients','2','--long','--out',"$rd\A") } };
  'needle'=@{ o='needle\needle.txt'; a={ param($rd) @('-u','tools\needle_bench.py','--url',$URL,'--out',"$rd\needle\needle.json") } };
  'needle-ladder'=@{ o='needle\ladder.txt'; a={ param($rd) @('-u','tools\needle_bench.py','--url',$URL,'--lengths','8k,16k,32k','--depths','10,50,90','--out',"$rd\needle\ladder.json") } };
  'polystrata-benchmark'=@{ o='polybench\polystrata-benchmark.txt'; a={ param($rd) @('-u','polystrata.py','benchmark','--model','qwen4-35b-a3b-ud-q4_k_xl','--port','8099','--json',"$rd\polybench\polystrata-benchmark.json") } }
}
foreach($k in 'N','O','P'){ $s=Select-String -Path $CFGS[$k].cfg -Pattern 'nvfp4|--kv|fp4|--dmtp|--batch|WIDE_MMA|MXFP8|draft-vocab-file|draft-head-q4|DRAFT_HEAD2|ple-direct|conversation_disk_store'; if($s){ Fail "FAILED: opt-in flag in config $k ($s)"; exit 5 } }
if(Get-ChildItem env: | ? { $_.Name -like 'STRATA*' }){ Fail 'FAILED: STRATA_* variable set'; exit 5 }
foreach($t in $PT,$P12T){ $cf=@(Get-ChildItem $t -Filter 'strata-qwen4-ud-q4_k_xl*.json' | % Name); Log "$t qwen4 UD-Q4_K_XL configs: $($cf -join ', ')"; if($cf.Count -ne 1){ Fail "FAILED: $t must hold one UD-Q4_K_XL config"; exit 6 } }

$STOPALL=0
foreach($run in $ORDER){
  if($STOPALL){ Log "skip $run (stopped)"; continue }
  if((Get-Date) -gt $DL){ Fail "STOPPED before ${run}: past 07:00, no new load"; $STOPALL=1; continue }
  $k=$run.Substring(0,1); $c=$CFGS[$k]; $rd="$RES\$run"; $STOP=0
  foreach($s in 'setup','A','needle','metrics','journal','verify','polybench'){ New-Item -ItemType Directory -Force "$rd\$s" | Out-Null }
  "$run = $k = $($c.label)" | Set-Content "$rd\LABEL.txt"
  $ca=ConsoleActive; if($ca){ Fail "STOPPED before ${run}: $ca"; $STOPALL=1; continue }
  if(Get-Health){ Fail "FAILED ${run}: port 8099 answers before the start"; $STOPALL=1; continue }
  $b=GpuBusy; if($b){ Fail "FAILED ${run}: GPU busy before the load: $b"; $STOPALL=1; continue }
  $cw=Get-Date; while([int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits).Trim() -ge 50 -and ((Get-Date)-$cw).TotalMinutes -lt 10){ Start-Sleep 10 }
  $coolS=[int]((Get-Date)-$cw).TotalSeconds
  Copy-Item $c.snap $c.prof -Force
  "$((Get-FileHash $c.prof).Hash.ToLower())  expert-profile at load start (restored from $(Split-Path $c.snap -Leaf))" | Set-Content "$rd\setup\expert-profile-sha256.txt"
  Copy-Item $c.cfg "$rd\setup\"
  "$(Get-Date -Format s) $(GpuLine) | cooled $coolS s | apps open: [$(AppsOpen)] | MemAvail $(MemAvailMiB) MiB | idle $((Get-Content "$J\idle.txt" -Tail 1))" | Set-Content "$rd\journal\gpu-before-load.txt"
  "compute apps: " + ((nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader) -join '; ') | Add-Content "$rd\journal\gpu-before-load.txt"
  $ELOG=(Get-Content $c.cfg -Raw | ConvertFrom-Json).log
  if(Test-Path $ELOG){ Move-Item $ELOG "$ELOG.before-$(Get-Date -Format HHmmss)" }
  $PY="$($c.pt)\.venv\Scripts\python.exe"
  Log "== $run ($k) start; $(GpuLine)"
  $srv=Start-Process -FilePath $PY -ArgumentList @("$($c.pt)\serve\server.py","--engine","strata","--config",$c.cfg,"--port","8099") -WorkingDirectory $c.pt -NoNewWindow -PassThru -RedirectStandardOutput "$rd\journal\server.txt" -RedirectStandardError "$rd\journal\server-stderr.txt"
  $null=$srv.Handle; $srv.Id | Set-Content "$J\poly-server.pid"
  $w=Start-Process powershell.exe -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',"$J\scripts\watch.ps1",$rd,$srv.Id) -WindowStyle Hidden -PassThru
  $ok=$false; $ls=Get-Date
  for($i=0;$i -lt 450;$i++){ $h=Get-Health; if($h -and $h.loaded){ $ok=$true; break }; if($srv.HasExited){ break }; Start-Sleep 2 }
  $loadS=[int]((Get-Date)-$ls).TotalSeconds
  if(-not $ok){ Fail "FAILED ${run}: no /health loaded in $loadS s (load failure)"; $STOP=1; $STOPALL=1 }
  else {
    Log "$run loaded in $loadS s"; "$loadS" | Set-Content "$rd\load_s.txt"
    ($h | ConvertTo-Json -Compress) | Set-Content "$rd\metrics\health.json"; Get-Page '/metrics' | Set-Content "$rd\metrics\before.json"
    Get-Content $ELOG -EA 0 | Select-String -Pattern 'engine started|loaded in|routed experts|sm_|device|VRAM|reserve|expert cache|conversation cache|draft|MTP|profile' | Select -First 40 | % { "$_" } | Set-Content "$rd\verify\load-lines.txt"
    $body='{"messages":[{"role":"user","content":"Reply with exactly the word: ready"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
    try { $resp=Invoke-WebRequest "$URL/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -UseBasicParsing -TimeoutSec 300; $resp.Content | Set-Content "$rd\verify\card-check.json"; $reply=(($resp.Content | ConvertFrom-Json).choices[0].message.content) } catch { "ERROR $($_.Exception.Message)" | Set-Content "$rd\verify\card-check.json"; $reply='' }
    "reply: [$reply]" | Add-Content "$rd\verify\card-check.json"
    $e=Get-Content $ELOG -EA 0 | Select-String -Pattern 'out of memory|cudaError|CUDA error|illegal|segmentation|access violation|abort|fatal' | Select -First 5
    if($reply -notmatch '(?i)ready'){ Fail "FAILED ${run}: card check reply [$reply] (garbage-output stop rule)"; $STOP=1; $STOPALL=1 }
    if($e){ Fail "FAILED ${run}: error line in engine log at load"; $STOP=1; $STOPALL=1 }
    $toolList=$c.tools; if($run -notin 'N1','O1'){ $toolList=@($toolList | ? { $_ -notlike 'needle*' }) }
    foreach($tn in $toolList){
      if($STOP){ break }
      $t=$TOOLDEFS[$tn]; $out="$rd\$($t.o)"; $argv=& $t.a $rd
      $ca=ConsoleActive; if($ca){ Fail "STOPPED ${run} before ${tn}: $ca"; $STOP=1; $STOPALL=1; break }
      Log "$run == $tn"
      $proc=Start-Process -FilePath $PY -ArgumentList $argv -WorkingDirectory $c.pt -NoNewWindow -PassThru -RedirectStandardOutput $out -RedirectStandardError "$out.err"; $null=$proc.Handle
      if(-not $proc.WaitForExit(600000)){ & taskkill.exe /PID $proc.Id /T /F | Out-Null; Fail "TIMEOUT ${run}: $tn over 10 min (that tool stopped)"; $rc=124 } else { $rc=$proc.ExitCode }
      if((Test-Path "$out.err") -and (Get-Item "$out.err").Length -gt 0){ Add-Content $out "`n--- stderr ---"; Get-Content "$out.err" | Add-Content $out }; Remove-Item "$out.err" -EA 0
      Log "$run $tn exit $rc"; "$tn,$rc" | Add-Content "$rd\tools-index.csv"
      if($rc -ne 0 -and $rc -ne 124){ Fail "NOTE ${run}: $tn exit $rc" }
      $h=Get-Health; if(-not ($h -and $h.loaded)){ Fail "FAILED ${run}: server not loaded after $tn (crash)"; $STOP=1; $STOPALL=1 }
      if(Test-Path "$rd\LOWMEM.txt"){ Fail "FAILED ${run}: $(Get-Content $rd\LOWMEM.txt)"; $STOP=1; $STOPALL=1 }
      if(Test-Path "$rd\HOT.txt"){ Fail "FAILED ${run}: $(Get-Content $rd\HOT.txt)"; $STOP=1; $STOPALL=1 }
      $starts=@(Select-String -Path $ELOG -Pattern 'engine started' -SimpleMatch -EA 0).Count; "$tn,$starts" | Add-Content "$rd\engine-starts.csv"
      if($starts -ne 1){ Fail "STOPPED ${run}: $starts 'engine started' lines after $tn (must be 1)"; $STOP=1; $STOPALL=1 }
    }
    Get-Page '/metrics' | Set-Content "$rd\metrics\after.json"
  }
  if(-not $srv.HasExited){ & taskkill.exe /PID $srv.Id /T 2>&1 | Out-Null; if(-not $srv.WaitForExit(30000)){ & taskkill.exe /PID $srv.Id /T /F 2>&1 | Out-Null; $null=$srv.WaitForExit(30000) } }
  New-Item "$rd\.stopwatch" -ItemType File -Force | Out-Null; Start-Sleep 6
  Copy-Item $ELOG "$rd\engine.log" -EA 0
  $e=Get-Content "$rd\engine.log","$rd\journal\server.txt","$rd\journal\server-stderr.txt" -EA 0 | Select-String -Pattern 'out of memory|cudaError|CUDA error|illegal address|segmentation|access violation|Traceback' | Select -First 8 | % { "$_" }
  if($e){ $e | Set-Content "$rd\error-scan.txt"; Fail "FAILED ${run}: OOM/CUDA/crash line in logs (error-scan.txt)"; $STOPALL=1 } else { 'none' | Set-Content "$rd\error-scan.txt" }
  $left=Get-Process strata-poly -EA 0; if($left){ Start-Sleep 15; $left=Get-Process strata-poly -EA 0; if($left){ Fail "NOTE ${run}: strata-poly still running after stop ($($left.Id -join ','))" } }
  Copy-Item $c.prof "$rd\expert-profile-end.txt" -EA 0
  Log "$run done; $(GpuLine)"
}
# put the profiles back: poly.13 official to its setup state (bundled seed), poly.12 to what it was before this job
Copy-Item "$RES\snapshots\poly13-expert-profile.txt" $N_PROF -Force; Copy-Item "$RES\snapshots\poly12-profile-before-job.txt" $P12PROF -Force
Log "profiles restored: poly.13 $((Get-FileHash $N_PROF).Hash.ToLower().Substring(0,12)) poly.12 $((Get-FileHash $P12PROF).Hash.ToLower().Substring(0,12))"
Log "$(GpuLine); all done stopall=$STOPALL"
