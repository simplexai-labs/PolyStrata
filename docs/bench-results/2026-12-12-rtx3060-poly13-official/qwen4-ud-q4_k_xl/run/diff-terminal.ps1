# Terminal .py files (no .venv/tests) changed or new in poly.13 vs poly.12, by sha256.
$New='<poly13>\terminal'; $Old='<poly12>\terminal'
$chg=@(); $add=@()
foreach($f in Get-ChildItem $New -Recurse -File -Include *.py | ? { $_.FullName -notmatch '\\\.venv\\|\\tests?\\|\\test_' -and $_.Name -notlike 'test_*' }){
  $rel=$f.FullName.Substring($New.Length+1); $oldf=Join-Path $Old $rel
  if(-not (Test-Path $oldf)){ $add+=$rel } elseif((Get-FileHash $oldf).Hash -ne (Get-FileHash $f.FullName).Hash){ $chg+=$rel }
}
"changed vs poly.12 ($($chg.Count)):"; $chg | % { "  $_" }
"new vs poly.12 ($($add.Count)):"; $add | % { "  $_" }
"benchmark tools: " + ((('tools\strata_bench.py','tools\needle_bench.py','polystrata.py') | % { $a=(Get-FileHash "$New\$_").Hash; $b=(Get-FileHash "$Old\$_").Hash; "$_ " + $(if($a -eq $b){'same'}else{'CHANGED'}) }) -join '; ')
"profiles dir: " + ((Get-ChildItem "$New\..\profiles","$New\profiles" -EA 0 | % FullName) -join ', ')
