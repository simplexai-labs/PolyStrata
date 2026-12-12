# SUPPLEMENTARY Tiel needle check (after the main standard-model run): poly.13 N1 found 2 of 3 at 32K (10% depth answered a misspelled key).
# One fresh poly.12 load (P9) and one fresh poly.13 load (N9) of Tiel, needle 32K + ladder only, to tell an engine change from the model. Made from std-bench.ps1.
# Standard models already on D: (coordinator msg_bc86f752fd4e, owner): Gemma 4 26B-A4B UD-Q4_K_M, Qwen3.6-35B-A3B UD-Q3_K_M, Tiel-Coder-35B-A3B UD-Q3_K_XL.
# Configs: poly.13 and poly.12 setup.py, unedited --yes defaults plus --vision no (std-setup.ps1 / std-setup12.ps1). Same tools as the Qwen4 run.
# Per model, fresh loads: N1 (poly.13: strata_bench, needle 32K, ladder, polystrata.py benchmark), P1 (poly.12: strata_bench, polystrata.py),
# N2 (poly.13: strata_bench, polystrata.py). Repeat rule: if any strata_bench metric (chat decode, 4K, 16K, agent decode, 2 clients) of P1 differs from
# the N1/N2 median by more than 5%, two more pairs P2 N3 P3 N4 (strata_bench, polystrata.py).
# Every load starts with no expert profile (a profile left by the previous load is moved into that load's folder, not deleted).
# Per load: console idle, GPU free (no compute app, util < 10 %, no game), GPU < 50 C, desktop VRAM recorded, exactly 1 "engine started" per load.
# Stop rules: 10-min tool limit (safety stop: recorded, the tool is rerun once), crash/OOM/CUDA, garbage output, MemAvailable < 4 GiB, GPU > 85 C 60 s, console input.
. <job>\scripts\common.ps1
$DLINE=[datetime]'2026-12-12T10:00:00'
$RSTD="$J\results-std-needle"; New-Item -ItemType Directory -Force $RSTD | Out-Null
$URL='http://127.0.0.1:8099'
$T13='<poly13>\terminal'; $T12='<poly12>\terminal'
$MLIST=@(
 @{key='tiel-ud-q3_k_xl';  name='tiel-coder-35b-a3b-ud-q3_k_xl'}
)
function FailStd($msg){ Log $msg; Add-Content "$RSTD\FAILURES-raw.txt" "$(Get-Date -Format s) $msg" }
function Get-Health { try { Invoke-RestMethod "$URL/health" -TimeoutSec 5 } catch { $null } }
function Get-Page($pth){ try { (Invoke-WebRequest "$URL$pth" -UseBasicParsing -TimeoutSec 20).Content } catch { "ERROR $($_.Exception.Message)" } }
function SbMetrics($runDir){
  $jf=Get-ChildItem "$runDir\A" -Recurse -Filter results.json -EA 0 | Select -First 1
  if(-not $jf){ return $null }
  $res=(Get-Content $jf.FullName -Raw | ConvertFrom-Json).results
  return @{ chat=[double]$res.chat.decode_tps.median; p4k=[double]$res.prompts.'4K'.prompt_tps.median; p16k=[double]$res.prompts.'16K'.prompt_tps.median;
            agent=[double]$res.agent.turn_decode_tps.median; cl2=[double]$res.clients.total_tps.median }
}
if(Get-ChildItem env: | ? { $_.Name -like 'STRATA*' }){ FailStd 'FAILED: STRATA_* variable set'; exit 5 }
foreach($mdl in $MLIST){ foreach($cfgPath in "$T13\strata-$($mdl.key).json","$T12\strata-$($mdl.key).json"){
  if(-not (Test-Path $cfgPath)){ FailStd "FAILED: config missing $cfgPath"; exit 5 }
  $hit=Select-String -Path $cfgPath -Pattern 'nvfp4|--kv |fp4|--dmtp|--batch|WIDE_MMA|MXFP8|draft-vocab-file|draft-head-q4|DRAFT_HEAD2|ple-direct|conversation_disk_store'
  if($hit){ FailStd "FAILED: opt-in flag in $cfgPath ($hit)"; exit 5 } } }

$STOPALL=0
foreach($mdl in $MLIST){
  if($STOPALL){ break }
  $MRES="$RSTD\$($mdl.key)"; New-Item -ItemType Directory -Force $MRES | Out-Null
  $seq=[System.Collections.ArrayList]@('P9','N9'); $idx=0; $repeatDone=$false
  while($idx -lt $seq.Count -and -not $STOPALL){
    $run=$seq[$idx]; $idx++
    if((Get-Date) -gt $DLINE){ FailStd "STOPPED before $($mdl.key) ${run}: past 10:00, no new load"; $STOPALL=1; break }
    $ver=$run.Substring(0,1); $TDIR= if($ver -eq 'N'){ $T13 } else { $T12 }
    $CFGF="$TDIR\strata-$($mdl.key).json"; $cj=Get-Content $CFGF -Raw | ConvertFrom-Json
    $PROF=$cj.args[[array]::IndexOf($cj.args,'--expert-profile')+1]; $ELOG=$cj.log
    $rd="$MRES\$run"; $STOP=0
    foreach($sub in 'setup','A','needle','metrics','journal','verify','polybench'){ New-Item -ItemType Directory -Force "$rd\$sub" | Out-Null }
    "$($mdl.key) $run = " + $(if($ver -eq 'N'){'poly.13 official (setup.py --yes, --vision no)'}else{'poly.12 official (setup.py --yes, --vision no), same conditions'}) | Set-Content "$rd\LABEL.txt"
    $ca=ConsoleActive; if($ca){ FailStd "STOPPED before $($mdl.key) ${run}: $ca"; $STOPALL=1; break }
    if(Get-Health){ FailStd "FAILED $($mdl.key) ${run}: port 8099 answers before the start"; $STOPALL=1; break }
    $busy=GpuBusy; if($busy){ FailStd "FAILED $($mdl.key) ${run}: GPU busy before the load: $busy"; $STOPALL=1; break }
    $cw=Get-Date; while([int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits).Trim() -ge 50 -and ((Get-Date)-$cw).TotalMinutes -lt 10){ Start-Sleep 10 }
    $coolS=[int]((Get-Date)-$cw).TotalSeconds
    if(Test-Path $PROF){ Move-Item $PROF "$rd\setup\expert-profile-found-at-start-moved-aside.txt"; "profile found at start: moved aside (load starts with none)" | Set-Content "$rd\setup\expert-profile-start.txt" } else { "no expert profile at start" | Set-Content "$rd\setup\expert-profile-start.txt" }
    Copy-Item $CFGF "$rd\setup\"
    "$(Get-Date -Format s) $(GpuLine) | cooled $coolS s | apps open: [$(AppsOpen)] | MemAvail $(MemAvailMiB) MiB | idle $((Get-Content "$J\idle.txt" -Tail 1))" | Set-Content "$rd\journal\gpu-before-load.txt"
    "compute apps: " + ((nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader) -join '; ') | Add-Content "$rd\journal\gpu-before-load.txt"
    if(Test-Path $ELOG){ Move-Item $ELOG "$ELOG.before-$(Get-Date -Format HHmmss)" }
    $PYX="$TDIR\.venv\Scripts\python.exe"
    Log "== $($mdl.key) $run start; $(GpuLine)"
    $srv=Start-Process -FilePath $PYX -ArgumentList @("$TDIR\serve\server.py","--engine","strata","--config",$CFGF,"--port","8099") -WorkingDirectory $TDIR -NoNewWindow -PassThru -RedirectStandardOutput "$rd\journal\server.txt" -RedirectStandardError "$rd\journal\server-stderr.txt"
    $null=$srv.Handle; $srv.Id | Set-Content "$J\poly-server.pid"
    $null=Start-Process powershell.exe -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',"$J\scripts\watch.ps1",$rd,$srv.Id) -WindowStyle Hidden -PassThru
    $ok=$false; $ls=Get-Date
    for($i=0;$i -lt 450;$i++){ $hl=Get-Health; if($hl -and $hl.loaded){ $ok=$true; break }; if($srv.HasExited){ break }; Start-Sleep 2 }
    $loadS=[int]((Get-Date)-$ls).TotalSeconds
    if(-not $ok){ FailStd "FAILED $($mdl.key) ${run}: no /health loaded in $loadS s (load failure)"; $STOP=1; $STOPALL=1 }
    else {
      Log "$($mdl.key) $run loaded in $loadS s"; "$loadS" | Set-Content "$rd\load_s.txt"
      ($hl | ConvertTo-Json -Compress) | Set-Content "$rd\metrics\health.json"; Get-Page '/metrics' | Set-Content "$rd\metrics\before.json"
      Get-Content $ELOG -EA 0 | Select-String -Pattern 'engine started|loaded in|routed experts|sm_|device|VRAM|reserve|expert cache|conversation cache|draft|MTP|profile' | Select -First 40 | % { "$_" } | Set-Content "$rd\verify\load-lines.txt"
      $body='{"messages":[{"role":"user","content":"Reply with exactly the word: ready"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
      try { $resp=Invoke-WebRequest "$URL/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -UseBasicParsing -TimeoutSec 300; $resp.Content | Set-Content "$rd\verify\card-check.json"; $reply=(($resp.Content | ConvertFrom-Json).choices[0].message.content) } catch { "ERROR $($_.Exception.Message)" | Set-Content "$rd\verify\card-check.json"; $reply='' }
      "reply: [$reply]" | Add-Content "$rd\verify\card-check.json"
      $errs=Get-Content $ELOG -EA 0 | Select-String -Pattern 'out of memory|cudaError|CUDA error|illegal|segmentation|access violation|abort|fatal' | Select -First 5
      if($reply -notmatch '(?i)ready'){ FailStd "FAILED $($mdl.key) ${run}: card check reply [$reply] (garbage-output stop rule)"; $STOP=1; $STOPALL=1 }
      if($errs){ FailStd "FAILED $($mdl.key) ${run}: error line in engine log at load"; $STOP=1; $STOPALL=1 }
      $toolNames=@('needle','needle-ladder')
      foreach($tn in $toolNames){
        if($STOP){ break }
        switch($tn){
          'strata_bench' { $outF="$rd\A\strata_bench.txt"; $argv2=@('-u','tools\strata_bench.py','--url',$URL,'--clients','2','--long','--out',"$rd\A") }
          'needle' { $outF="$rd\needle\needle.txt"; $argv2=@('-u','tools\needle_bench.py','--url',$URL,'--out',"$rd\needle\needle.json") }
          'needle-ladder' { $outF="$rd\needle\ladder.txt"; $argv2=@('-u','tools\needle_bench.py','--url',$URL,'--lengths','8k,16k,32k','--depths','10,50,90','--out',"$rd\needle\ladder.json") }
          'polystrata-benchmark' { $outF="$rd\polybench\polystrata-benchmark.txt"; $argv2=@('-u','polystrata.py','benchmark','--model',$mdl.name,'--port','8099','--json',"$rd\polybench\polystrata-benchmark.json") }
        }
        for($try=1; $try -le 2; $try++){
          $ca=ConsoleActive; if($ca){ FailStd "STOPPED $($mdl.key) $run before ${tn}: $ca"; $STOP=1; $STOPALL=1; break }
          Log "$($mdl.key) $run == $tn (try $try)"
          $proc=Start-Process -FilePath $PYX -ArgumentList $argv2 -WorkingDirectory $TDIR -NoNewWindow -PassThru -RedirectStandardOutput $outF -RedirectStandardError "$outF.err"; $null=$proc.Handle
          if(-not $proc.WaitForExit(600000)){ & taskkill.exe /PID $proc.Id /T /F | Out-Null; FailStd "TIMEOUT $($mdl.key) ${run}: $tn over 10 min (safety stop; try $try)"; $rc=124; Move-Item $outF "$outF.timeout-try$try" -Force -EA 0 } else { $rc=$proc.ExitCode }
          if((Test-Path "$outF.err") -and (Get-Item "$outF.err").Length -gt 0){ Add-Content $outF "`n--- stderr ---"; Get-Content "$outF.err" | Add-Content $outF }; Remove-Item "$outF.err" -EA 0
          Log "$($mdl.key) $run $tn exit $rc"; "$tn,$rc,try$try" | Add-Content "$rd\tools-index.csv"
          if($rc -ne 124){ break }
        }
        if($rc -ne 0 -and $rc -ne 124){ FailStd "NOTE $($mdl.key) ${run}: $tn exit $rc" }
        $hl=Get-Health; if(-not ($hl -and $hl.loaded)){ FailStd "FAILED $($mdl.key) ${run}: server not loaded after $tn (crash)"; $STOP=1; $STOPALL=1 }
        if(Test-Path "$rd\LOWMEM.txt"){ FailStd "FAILED $($mdl.key) ${run}: $(Get-Content $rd\LOWMEM.txt)"; $STOP=1; $STOPALL=1 }
        if(Test-Path "$rd\HOT.txt"){ FailStd "FAILED $($mdl.key) ${run}: $(Get-Content $rd\HOT.txt)"; $STOP=1; $STOPALL=1 }
        $starts=@(Select-String -Path $ELOG -Pattern 'engine started' -SimpleMatch -EA 0).Count; "$tn,$starts" | Add-Content "$rd\engine-starts.csv"
        if($starts -ne 1){ FailStd "STOPPED $($mdl.key) ${run}: $starts 'engine started' lines after $tn (must be 1)"; $STOP=1; $STOPALL=1 }
      }
      Get-Page '/metrics' | Set-Content "$rd\metrics\after.json"
    }
    if(-not $srv.HasExited){ & taskkill.exe /PID $srv.Id /T 2>&1 | Out-Null; if(-not $srv.WaitForExit(30000)){ & taskkill.exe /PID $srv.Id /T /F 2>&1 | Out-Null; $null=$srv.WaitForExit(30000) } }
    New-Item "$rd\.stopwatch" -ItemType File -Force | Out-Null; Start-Sleep 6
    Copy-Item $ELOG "$rd\engine.log" -EA 0
    $errs=Get-Content "$rd\engine.log","$rd\journal\server.txt","$rd\journal\server-stderr.txt" -EA 0 | Select-String -Pattern 'out of memory|cudaError|CUDA error|illegal address|segmentation|access violation|Traceback' | Select -First 8 | % { "$_" }
    if($errs){ $errs | Set-Content "$rd\error-scan.txt"; FailStd "FAILED $($mdl.key) ${run}: OOM/CUDA/crash line in logs (error-scan.txt)"; $STOPALL=1 } else { 'none' | Set-Content "$rd\error-scan.txt" }
    $left=Get-Process strata-poly -EA 0; if($left){ Start-Sleep 15; $left=Get-Process strata-poly -EA 0; if($left){ FailStd "NOTE $($mdl.key) ${run}: strata-poly still running after stop ($($left.Id -join ','))" } }
    if(Test-Path $PROF){ Move-Item $PROF "$rd\expert-profile-end.txt" -Force }
    Log "$($mdl.key) $run done; $(GpuLine)"
    # repeat rule after N2
    if($false -and $run -eq 'N2' -and -not $repeatDone -and -not $STOPALL){
      $a1=SbMetrics "$MRES\N1"; $a2=SbMetrics "$MRES\N2"; $pb=SbMetrics "$MRES\P1"; $over=@()
      if($a1 -and $a2 -and $pb){ foreach($mk in 'chat','p4k','p16k','agent','cl2'){ $nm=($a1[$mk]+$a2[$mk])/2; $dp=($nm-$pb[$mk])/$pb[$mk]*100; "$mk N-median $([math]::Round($nm,2)) P1 $([math]::Round($pb[$mk],2)) diff $([math]::Round($dp,1))%" | Add-Content "$MRES\repeat-check.txt"; if([math]::Abs($dp) -gt 5){ $over+=$mk } } }
      if($over.Count){ Log "$($mdl.key): >5% on $($over -join ',') -> two more pairs P2 N3 P3 N4"; "repeat: yes ($($over -join ','))" | Add-Content "$MRES\repeat-check.txt"; $null=$seq.AddRange(@('P2','N3','P3','N4')) } else { "repeat: no" | Add-Content "$MRES\repeat-check.txt" }
      $repeatDone=$true
    }
  }
}
Log "$(GpuLine); all done stopall=$STOPALL"
