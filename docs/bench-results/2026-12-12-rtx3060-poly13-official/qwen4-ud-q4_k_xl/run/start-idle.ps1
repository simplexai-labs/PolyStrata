# Starts idle-monitor.ps1 in the desktop session as a one-shot interactive task (no trigger); the task is removed by stop-idle.ps1.
$J='<job>'; $tn='<host>-Poly13-IdleMonitor'
Remove-Item "$J\.stopidle" -EA 0
$u=[Security.Principal.WindowsIdentity]::GetCurrent().Name
$a=New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File $J\scripts\idle-monitor.ps1"
$p=New-ScheduledTaskPrincipal -UserId $u -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $tn -Action $a -Principal $p -Settings (New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 8)) -Force | Out-Null
Start-ScheduledTask -TaskName $tn; Start-Sleep 25
"task: " + (Get-ScheduledTask -TaskName $tn).State; Get-Content "$J\idle.txt" -Tail 3
