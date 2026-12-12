# watch.ps1 DIR OWNERPID: every 2 s GPU memory/util/temp/power, every 5 s MemAvailable.
# Stop rules (owned server tree only): MemAvailable < 4096 MiB -> LOWMEM.txt; GPU >= 86 C for 60 s -> HOT.txt.
param([string]$Dir,[int]$Owner)
$hot=0
while($true){
  $t=Get-Date -Format 'HH:mm:ss'
  $g=(nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits)
  "$t $g" | Add-Content "$Dir\vram.txt"
  $temp=[int](($g -split ',')[2].Trim()); if($temp -gt 85){ $hot++ } else { $hot=0 }
  if($hot -ge 30){ "$t GPU $temp C above 85 C for 60 s" | Set-Content "$Dir\HOT.txt"; if($Owner){ & taskkill.exe /PID $Owner /T /F | Out-Null }; break }
  if([int]((Get-Date).Second) % 5 -lt 2){
    $m=[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024); "$t $m" | Add-Content "$Dir\memavail.txt"
    if($m -lt 4096){ "$t MemAvailable $m MiB < 4096" | Set-Content "$Dir\LOWMEM.txt"; if($Owner){ & taskkill.exe /PID $Owner /T /F | Out-Null }; break }
  }
  if(Test-Path "$Dir\.stopwatch"){ break }
  Start-Sleep 2
}
