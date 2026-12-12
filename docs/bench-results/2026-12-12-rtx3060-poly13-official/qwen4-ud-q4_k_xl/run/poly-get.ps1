# PolyStrata v0.2.20-poly.13: tag v0.2.20-poly.13 (annotated c1d56b28 -> commit 7c055a76), Windows CUDA engine package verified, source unpacked into its own folder, venv.
$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'
$J='<job>'; $P='<poly13>'; $PT="$P\terminal"
$dl="$J\dl"; $pkg="$J\pkg"; New-Item -ItemType Directory -Force $dl,$pkg | Out-Null
$asset='strata-poly-windows-x64-3a6089fcbb7c60ba.zip'; $want='26c322c8958769037affd01118d29b6fa863b24c9336314413d55409aae5be41'; $wantBytes=115289357
if(-not (Test-Path "$pkg\$asset")){ & curl.exe -L --fail --retry 3 --silent --show-error "https://github.com/simplexai-labs/PolyStrata/releases/download/v0.2.20-poly.13/$asset" -o "$pkg\$asset"; if($LASTEXITCODE){throw "asset download failed"} }
$h=(Get-FileHash "$pkg\$asset" -Algorithm SHA256).Hash.ToLower(); $n=(Get-Item "$pkg\$asset").Length
"asset $asset bytes $n sha256 $h"
if($h -ne $want -or $n -ne $wantBytes){ throw "ASSET MISMATCH" }; "asset verified against the release notes and the GitHub asset digest"
$src="$dl\PolyStrata-7c055a76.zip"
if(-not (Test-Path $src)){ & curl.exe -L --fail --retry 3 --silent --show-error "https://codeload.github.com/simplexai-labs/PolyStrata/zip/7c055a76967ea96006c82a996472f66daf0cad96" -o $src; if($LASTEXITCODE){throw "source download failed"} }
"source zip sha256 " + (Get-FileHash $src -Algorithm SHA256).Hash.ToLower() + " bytes " + (Get-Item $src).Length
if(Test-Path $P){ throw "$P exists already" }
$tmp="$dl\unz"; if(Test-Path $tmp){ throw "$tmp exists" }; New-Item -ItemType Directory $tmp | Out-Null
Push-Location $tmp; & C:\Windows\System32\tar.exe -xf $src; $rc=$LASTEXITCODE; Pop-Location; if($rc){throw "unpack failed $rc"}
$top=Get-ChildItem $tmp -Directory | Select -First 1; Move-Item $top.FullName $P; Remove-Item $tmp
foreach($f in 'terminal\setup.py','terminal\polystrata.py','terminal\tools\strata_bench.py','terminal\tools\needle_bench.py','terminal\serve\server.py'){ (Get-FileHash "$P\$f" -Algorithm SHA256).Hash.ToLower() + "  $f" }
& D:\Tools\Python312\python.exe -m venv "$PT\.venv"; if($LASTEXITCODE){throw "venv failed"}
& "$PT\.venv\Scripts\python.exe" --version
"files: " + (Get-ChildItem $P -Recurse -File).Count
$O='<poly12>\terminal'
foreach($f in Get-ChildItem $PT -Recurse -File -Include *.py | ? { $_.FullName -notmatch '\\\.venv\\|\\tests?\\' }){
  $rel=$f.FullName.Substring($PT.Length+1); $o=Join-Path $O $rel
  if(-not (Test-Path $o)){ "new vs poly.12: $rel" } elseif((Get-FileHash $o).Hash -ne (Get-FileHash $f.FullName).Hash){ "changed vs poly.12: $rel" }
}
