# coordinator msg_bc86f752fd4e (owner): official runs of the 3 standard models already on D: (Gemma 4 UD-Q4_K_M, Qwen3.6 UD-Q3_K_M, Tiel UD-Q3_K_XL).
# setup.py of poly.13 and of poly.12, unedited, --yes defaults, except --vision no: images default ON for these families on NVIDIA and would
# download an image encoder (0.9-1.2 GB; no downloads allowed). Model files: the verified <old-poly-data> files, hard-linked into each version's
# own data dir (the old folder and its packs/profiles are not touched); empty pack folders pre-created so setup does not pick the old packs.
# HF_ENDPOINT points at a closed local port so any download attempt fails instead of downloading.
$ErrorActionPreference='Continue'
$J='<job>'; $OLD='<old-poly-data>'
$env:PYTHONIOENCODING='utf-8'; $env:HF_ENDPOINT='http://127.0.0.1:9'; $env:STRATA_POLY_PREBUILT_URL="$J\pkg\"
$M=@(
 @{fam='gemma4'; q='UD-Q4_K_M';  dir='gemma4-UD-Q4_K_M';  pack='gemma4-ud-q4_k_m'; files=@('gemma-4-26B-A4B-it-UD-Q4_K_M.gguf','mtp-gemma-4-26B-A4B-it-Q8_0.gguf')},
 @{fam='qwen36'; q='UD-Q3_K_M';  dir='qwen36-UD-Q3_K_M';  pack='qwen36-ud-q3_k_m'; files=@('Qwen3.6-35B-A3B-UD-Q3_K_M.gguf')},
 @{fam='tiel';   q='UD-Q3_K_XL'; dir='tiel-UD-Q3_K_XL';   pack='tiel-ud-q3_k_xl';  files=@('Tiel-Coder-35B-A3B-MTP-UD-Q3_K_XL.gguf')}
)
"gemma mtp sidecar sha256 (poly.13 pin 6326fb9f...): " + (Get-FileHash "$OLD\models\gemma4-UD-Q4_K_M\mtp-gemma-4-26B-A4B-it-Q8_0.gguf").Hash.ToLower()
foreach($v in @(@{n='poly.13'; P='<poly13>'; D='<poly13-data>'}, @{n='poly.12'; P='<poly12>'; D='<poly12-data>'})){
  $PT="$($v.P)\terminal"
  foreach($m in $M){
    $md="$($v.D)\models\$($m.dir)"; New-Item -ItemType Directory -Force $md,"$($v.D)\packs\$($m.pack)" | Out-Null
    foreach($f in $m.files){ if(-not (Test-Path "$md\$f")){ New-Item -ItemType HardLink -Path "$md\$f" -Target "$OLD\models\$($m.dir)\$f" | Out-Null }; "$($v.n) linked $f " + (Get-Item "$md\$f").Length }
    "===== $($v.n) setup.py --family $($m.fam) --model $($m.q) --vision no --yes --no-start  $(Get-Date -Format o)"
    Push-Location $PT
    & "$PT\.venv\Scripts\python.exe" -u setup.py --family $m.fam --model $m.q --vision no --yes --no-start --data-dir $v.D --host 127.0.0.1 --port 8099 2>&1 | % { "$_" } | ? { $_ -notmatch 'checking .*GB \(' }
    "setup exit $LASTEXITCODE"
    Pop-Location
  }
  Get-ChildItem $PT -Filter 'strata-*.json' | % { "--- $($v.n) $($_.Name)"; Get-Content $_.FullName -Raw }
  "--- $($v.n) opt-in flag check (must be none):"
  $hit=Select-String -Path "$PT\strata-*.json" -Pattern 'nvfp4|--kv |fp4|--dmtp|--batch|WIDE_MMA|MXFP8|draft-vocab-file|draft-head-q4|DRAFT_HEAD2|ple-direct|conversation_disk_store' -EA 0
  if($hit){ $hit | % { "FOUND $_" } } else { "none" }
}
"old folder untouched check: " + ((Get-ChildItem $OLD -Recurse -File | ? { $_.LastWriteTime -gt (Get-Date).AddHours(-1) } | % FullName) -join ', ')
