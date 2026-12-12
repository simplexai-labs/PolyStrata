# Runs in the desktop session (one-shot interactive task): every 10 s, seconds since the last keyboard/mouse input -> idle.txt. Ends at the stop file or 09:00.
Add-Type -Namespace W -Name U -MemberDefinition '[StructLayout(LayoutKind.Sequential)] public struct LII { public uint cbSize; public uint dwTime; } [DllImport("user32.dll")] public static extern bool GetLastInputInfo(ref LII p);'
$J='<job>'; $end=[datetime]'2026-12-12T09:00:00'
while((Get-Date) -lt $end -and -not (Test-Path "$J\.stopidle")){
  $l=New-Object W.U+LII; $l.cbSize=8; [void][W.U]::GetLastInputInfo([ref]$l)
  $idle=[int](([uint32][Environment]::TickCount - $l.dwTime)/1000)
  "$(Get-Date -Format 'HH:mm:ss') $idle" | Add-Content "$J\idle.txt"
  Start-Sleep 10
}
