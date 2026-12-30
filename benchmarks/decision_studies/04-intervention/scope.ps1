# Run at repository root. Snapshot git status only, never change the index or other files.
param([switch]$Snapshot)
$ErrorActionPreference = "Stop"
$work = ".scratch/decision-studies/04-intervention"
$code = "benchmarks/decision_studies/04-intervention"
$report = "specs/13-adaptive/research/parallel-studies/out/04-intervention"
if (-not (Test-Path -LiteralPath "$code/scope.ps1")) { throw "Run at the project root" }
$head = git rev-parse HEAD
if ($LASTEXITCODE) { throw "Missing git HEAD" }
$status = @(git --no-optional-locks status --porcelain=v1 --untracked-files=all)
if ($LASTEXITCODE) { throw "git status failed" }
$others = $status | Where-Object { $_ -notlike "*04-intervention/*" }
if ($Snapshot) {
    [void][System.IO.Directory]::CreateDirectory((Join-Path (Get-Location).Path $work))
    [System.IO.File]::WriteAllLines((Join-Path (Get-Location).Path "$work/reproduction-before.txt"), [string[]]@($others))
    Write-Output "Recorded reproduction status at $head"
    exit 0
}
$baseline = "$work/reproduction-before.txt"
if (-not (Test-Path -LiteralPath $baseline)) { $baseline = "$work/before.txt" }
$delta = @(Compare-Object -ReferenceObject @(Get-Content -LiteralPath $baseline -Encoding UTF8) -DifferenceObject @($others))
$outside = @($delta | Where-Object {
    $_.SideIndicator -ne '=>' -or $_.InputObject -notmatch '^\?\? (benchmarks/decision_studies|specs/13-adaptive/research/parallel-studies/out)/(01-attribution|02-memory|03-value)/'
})
$misplaced = @($status | Where-Object {
    $_ -like "*04-intervention/*" -and $_.Substring(3) -notmatch "^(?:$code|$report|$work)/"
})
$reviews = @("REPORT.md", "branches.html", "result.json")
$program = @("README.md","collect.py","grade.py","diagnostics.py","online.py","simulator.py","scope.ps1","test_audit.py","test_study.py","verify.py")
if (Compare-Object $reviews @(Get-ChildItem -LiteralPath $report -Force -Name)) { throw "Unexpected report set" }
if (Compare-Object $program @(Get-ChildItem -LiteralPath $code -Force -Name)) { throw "Unexpected script set" }
if ($outside.Count -or $misplaced.Count) {
    $outside
    $misplaced
    throw "Inspect concurrent changes"
}
Write-Output "HEAD $head. Script and output lists match. Status differences outside 04 are $($delta.Count) parallel-study additions."
