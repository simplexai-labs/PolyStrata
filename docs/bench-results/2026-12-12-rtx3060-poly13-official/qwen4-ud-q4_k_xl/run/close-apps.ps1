# owner via coordinator msg_503e5a880252 (2026-12-12): close Steam, Edge and Meta Horizon for the poly.13 benchmark; graceful first, force only leftovers. Do not reopen.
$J='<job>'
function V { (nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader).Trim() }
function Targets { Get-Process -EA 0 | ? { $_.ProcessName -in 'steam','steamwebhelper','msedge','OVRServer_x64','OVRRedir','oculus-platform-runtime','MQRDCrashpadHandler','RemoteDesktopCompanion' -or ($_.ProcessName -eq 'Client' -and $_.Path -like 'C:\Program Files\Meta Horizon\*') } }
"== before $(Get-Date -Format o)"; "GPU util,VRAM: $(V)"; "targets: " + ((Targets | Sort ProcessName | % { "$($_.ProcessName)/$($_.Id)" }) -join ', ')
@'
$log='<job>\logs\close-apps-session.log'
Add-Type -Namespace W -Name U -MemberDefinition '[StructLayout(LayoutKind.Sequential)] public struct LII { public uint cbSize; public uint dwTime; } [DllImport("user32.dll")] public static extern bool GetLastInputInfo(ref LII p);'
$l=New-Object W.U+LII; $l.cbSize=8; [void][W.U]::GetLastInputInfo([ref]$l); $idle=[int](([uint32][Environment]::TickCount - $l.dwTime)/1000)
"start $(Get-Date -Format o) session=$((Get-Process -Id $PID).SessionId) console idle $idle s" | Out-File $log
if($idle -lt 300){ "ABORT: console input $idle s ago, someone may be using the PC; nothing closed" | Out-File $log -Append; exit }
$s=(Get-Process steam -EA 0 | select -First 1).Path
if($s){ "steam -shutdown via $s" | Out-File $log -Append; Start-Process $s -ArgumentList '-shutdown' }
Get-Process msedge -EA 0 | ? { $_.MainWindowHandle -ne 0 } | % { "edge CloseMainWindow $($_.Id): " + $_.CloseMainWindow() | Out-File $log -Append }
Get-Process Client -EA 0 | ? { $_.Path -like 'C:\Program Files\Meta Horizon\*' -and $_.MainWindowHandle -ne 0 } | % { "meta client CloseMainWindow $($_.Id): " + $_.CloseMainWindow() | Out-File $log -Append }
'@ | Set-Content "$J\scripts\close-apps-session.ps1"
$u=[Security.Principal.WindowsIdentity]::GetCurrent().Name; $tn='<host>-Poly13-CloseApps'
$a=New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File $J\scripts\close-apps-session.ps1"
$p=New-ScheduledTaskPrincipal -UserId $u -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $tn -Action $a -Principal $p -Settings (New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 5)) -Force | Out-Null
Start-ScheduledTask -TaskName $tn; Start-Sleep 8
$sl=Get-Content "$J\logs\close-apps-session.log" -EA 0; $sl
if($sl -match 'ABORT'){ Unregister-ScheduledTask -TaskName $tn -Confirm:$false; "aborted, task removed"; exit }
"== Meta: stopping OVRService (start type left as is)"; Stop-Service OVRService -EA Continue; (Get-Service OVRService -EA 0 | % { "OVRService $($_.Status) $($_.StartType)" })
for($i=0;$i -lt 10;$i++){ Start-Sleep 3; if(-not (Targets)){ break } }
Get-Content "$J\logs\close-apps-session.log" -EA 0 | Select -Skip 1
Unregister-ScheduledTask -TaskName $tn -Confirm:$false; "task removed: " + (-not (Get-ScheduledTask -TaskName $tn -EA 0))
"== after graceful ($(Get-Date -Format o)): " + ((Targets | Sort ProcessName | % { "$($_.ProcessName)/$($_.Id)" }) -join ', ')
$left=@(Targets); if($left){ "force-closing leftovers by PID:"; $left | % { "  $($_.ProcessName)/$($_.Id): " + ((taskkill /F /PID $_.Id 2>&1) -join ' ') } }
Start-Sleep 20
"== after $(Get-Date -Format o)"; "left: " + ((Targets | % { "$($_.ProcessName)/$($_.Id)" }) -join ', '); "GPU util,VRAM: $(V)"
"compute apps:"; cmd /c "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader"
