# Download Unsloth Qwen4-35B-A3B UD-Q4_K_XL shard 1 at the revision poly.13 pins (3260a77d, the 2026-12-07 MTP update) and verify it against poly.13's QWEN4_FILES pin.
# Own new folder; resumable (curl -C -). Free-space guard: stop if D: would drop below 15 GB.
$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'
$M='<qwen4-1207-models>\UD-Q4_K_XL'; New-Item -ItemType Directory -Force $M | Out-Null
$n='Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'; $bytes=24719106144; $want='df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6'
$url="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/$n"
$have=0; if(Test-Path "$M\$n"){ $have=(Get-Item "$M\$n").Length }
$free=(Get-PSDrive D).Free; $after=$free-($bytes-$have)
"start $(Get-Date -Format o) D free {0:N1} GB, after download {1:N1} GB" -f ($free/1e9),($after/1e9)
if($after -lt 15e9){ throw "STOP: D: would have {0:N1} GB free (< 15 GB)" -f ($after/1e9) }
& curl.exe -L --fail --retry 5 --retry-delay 10 -C - --silent --show-error $url -o "$M\$n"; if($LASTEXITCODE){ throw "curl exit $LASTEXITCODE" }
$len=(Get-Item "$M\$n").Length; "downloaded $len bytes $(Get-Date -Format o)"
$h=(Get-FileHash "$M\$n" -Algorithm SHA256).Hash.ToLower(); "sha256 $h"
if($len -ne $bytes -or $h -ne $want){ "MISMATCH (want $bytes $want)" } else { "VERIFIED against poly.13 pin" }
"$h  $n" | Set-Content "$M\SHA256.txt"
"end $(Get-Date -Format o)"
