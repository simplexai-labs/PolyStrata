$J='<job>'; $tn='<host>-Poly13-IdleMonitor'
New-Item "$J\.stopidle" -ItemType File -Force | Out-Null; Start-Sleep 12
Stop-ScheduledTask -TaskName $tn -EA 0; Unregister-ScheduledTask -TaskName $tn -Confirm:$false -EA 0
"idle task removed: " + (-not (Get-ScheduledTask -TaskName $tn -EA 0))
