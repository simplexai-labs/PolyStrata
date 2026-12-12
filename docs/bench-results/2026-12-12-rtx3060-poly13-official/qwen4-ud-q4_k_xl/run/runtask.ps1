# runtask.ps1 NAME SCRIPT : run SCRIPT in a one-shot S4U task (survives SSH), output to job\logs\NAME.log; the task removes itself when done.
param([string]$Name,[string]$Script)
$J='<job>'; New-Item -ItemType Directory -Force "$J\logs" | Out-Null
$tn="<host>-JobPoly13-$Name"
$u=[System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$cmd="-NoProfile -ExecutionPolicy Bypass -Command `"& '$J\scripts\$Script' *>&1 | Out-File -Encoding utf8 -Append '$J\logs\$Name.log'; Unregister-ScheduledTask -TaskName '$tn' -Confirm:`$false`""
$a=New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $cmd -WorkingDirectory $J
$p=New-ScheduledTaskPrincipal -UserId $u -LogonType S4U -RunLevel Limited
$s=New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 7) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $tn -Action $a -Principal $p -Settings $s -Description 'poly.13 job 2026-12-12 (owner via coordinator): one-shot, no trigger' -Force | Out-Null
Start-ScheduledTask -TaskName $tn; "started $tn -> $J\logs\$Name.log"
