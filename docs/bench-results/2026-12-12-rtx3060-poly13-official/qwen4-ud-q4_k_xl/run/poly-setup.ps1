# poly.13 setup.py, unedited: --family qwen4 with its own defaults on this PC; server on 127.0.0.1:8099; no start.
# Model: shard 1 = the verified 2026-12-07 MTP update (qwen4-1207mtp-20261212), shard 2 = the verified Dec 3 shard (unchanged pin), both hard-linked. Engine: the verified asset from the job's pkg folder.
$ErrorActionPreference='Continue'
. <job>\scripts\common.ps1
$m="$D\models\qwen4-UD-Q4_K_XL"; New-Item -ItemType Directory -Force $m | Out-Null
$src=@{1='<qwen4-1207-models>\UD-Q4_K_XL'; 2='<qwen4-models>\models\UD-Q4_K_XL'}
foreach($i in 1,2){ $n="Qwen4-35B-A3B-UD-Q4_K_XL-0000$i-of-00002.gguf"; if(-not (Test-Path "$m\$n")){ New-Item -ItemType HardLink -Path "$m\$n" -Target "$($src[$i])\$n" | Out-Null }; "linked $n " + (Get-Item "$m\$n").Length + " <- $($src[$i])" }
$env:STRATA_POLY_PREBUILT_URL="$J\pkg\"
Get-ChildItem env: | ? { $_.Name -like 'STRATA*' } | % { "env $($_.Name)=$($_.Value)" }
Set-Location $PT
"setup start $(Get-Date -Format o)"
& "$PT\.venv\Scripts\python.exe" -u setup.py --family qwen4 --yes --no-start --data-dir $D --host 127.0.0.1 --port 8099 2>&1 | % { "$_" }
"setup exit $LASTEXITCODE $(Get-Date -Format o)"
Get-ChildItem $PT -Filter strata-*.json | % { "--- $($_.Name)"; Get-Content $_.FullName -Raw }
Get-ChildItem $PT -Filter run-*.* | % { "--- $($_.Name)"; Get-Content $_.FullName -Raw }
"--- opt-in flag check (must be none):"
$hit=Select-String -Path "$PT\strata-*.json","$PT\run-*.*" -Pattern 'nvfp4|--kv|fp4|--dmtp|--batch|WIDE_MMA|MXFP8|draft-vocab-file|draft-head-q4|DRAFT_HEAD2|ple-direct|conversation_disk_store' -EA 0
if($hit){ $hit | % { "FOUND $_" } } else { "none" }
"engine-poly BUILD.json: " + ((Get-Content "$PT\engine-poly\BUILD.json" -Raw -EA 0) -replace '\s+',' ')
"profiles: " + ((Get-ChildItem "$PT\engine-poly\profiles","$PT\profiles" -Recurse -File -EA 0 | % { "$($_.FullName) $((Get-FileHash $_.FullName).Hash.ToLower().Substring(0,16))" }) -join '; ')
