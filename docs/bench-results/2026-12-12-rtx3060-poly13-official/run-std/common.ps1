# Shared helpers for the poly.13 job (dot-sourced). From the poly.12 job's common.ps1; GpuBusy no longer counts Steam/Meta as busy (recorded instead), per coordinator msg_59d71c80c4bd.
$J='<job>'
$env:PYTHONIOENCODING='utf-8'; $env:PYTHONDONTWRITEBYTECODE='1'
$P='<poly13>'; $PT="$P\terminal"; $D='<poly13-data>'
function Log($m){ "$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ss') $m" }
function GpuBusy {
  $t = (nvidia-smi) -join "`n"
  $c = @([regex]::Matches($t, '\|\s+\d+\s+N/A\s+N/A\s+(\d+)\s+C\s+(\S+)') | % { "$($_.Groups[1].Value) $($_.Groups[2].Value)" })
  $u = [int](nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits).Trim()
  $g = @(Get-Process | ? { $_.ProcessName -match '^(RobloxPlayerBeta|javaw|Minecraft.*|bf\d+|FortniteClient.*|r5apex|cs2|VRChat|strata-poly|strata-q4-lite|strata|llama-server)$' } | % ProcessName)
  $why = @(); if($c.Count){ $why += "compute: $($c -join ', ')" }; if($u -ge 10){ $why += "util $u %" }; if($g.Count){ $why += "apps: $($g -join ',')" }
  return ($why -join '; ')
}
function AppsOpen { (@(Get-Process steam,OVRServer_x64,Client,msedge,Malwarebytes -EA 0 | % ProcessName | Sort -Unique) -join ',') }
function GpuLine { (nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader) }
function MemAvailMiB { [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024) }
function ConsoleActive {
  $f="$J\idle.txt"; if(-not (Test-Path $f)){ return 'idle monitor not running' }
  $l=(Get-Content $f -Tail 1) -split ' '; $age=((Get-Date)-(Get-Item $f).LastWriteTime).TotalSeconds
  if($age -gt 60){ return "idle monitor stale ($([int]$age) s)" }
  if([int]$l[1] -lt 120){ return "console input $($l[1]) s ago" }
  return ''
}
