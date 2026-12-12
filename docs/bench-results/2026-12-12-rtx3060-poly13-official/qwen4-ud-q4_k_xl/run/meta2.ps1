# Second graceful attempt to stop Meta Horizon's runtime (OVRService respawned its processes), then report.
function V { (nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader).Trim() }
"before $(Get-Date -Format o): GPU $(V); " + ((Get-Service OVRService | % { "OVRService $($_.Status) $($_.StartType)" }))
"procs: " + ((Get-Process OVRServer_x64,OVRRedir,oculus-platform-runtime,MQRDCrashpadHandler,RemoteDesktopCompanion -EA 0 | % { "$($_.ProcessName)/$($_.Id) start=$($_.StartTime.ToString('HH:mm:ss'))" }) -join ', ')
try { Stop-Service OVRService -ErrorAction Stop; "stopped" } catch { "stop failed: $($_.Exception.Message)" }
Start-Sleep 20
"after: GPU $(V); " + ((Get-Service OVRService | % { "OVRService $($_.Status)" })) + "; procs: " + ((Get-Process OVRServer_x64,OVRRedir,oculus-platform-runtime,MQRDCrashpadHandler,RemoteDesktopCompanion -EA 0 | % { "$($_.ProcessName)/$($_.Id)" }) -join ', ')
