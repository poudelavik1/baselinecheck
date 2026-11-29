# Split DATASETS\asawhole (Crack + Noncrack) into train/val/test 80/10/10 and zip it for the server.
# Run it when you are ready (nothing is split until then), from the repo folder:
#     powershell -ExecutionPolicy Bypass -File scripts\make_split_v3.ps1            # preview: counts only
#     powershell -ExecutionPolicy Bypass -File scripts\make_split_v3.ps1 -Write     # write split_v3 + split_v3.zip
# How it splits: scripts/split_dataset.py (grouped by photo / 8x8-tile face block, stratified per dataset
# and crack / no crack, seed 42). The source folder is never changed; an existing split is never overwritten.
param(
    [switch]$Write,
    [string]$Source = "E:\STRUCTURAL ENGINEERING\thesis\crackdetection\DATASETS\asawhole",
    [string]$Output = "E:\STRUCTURAL ENGINEERING\thesis\crackdetection\DATASETS\split_v3",
    [int]$Seed = 42
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONIOENCODING = "utf-8"

if (-not $Write) {
    python -W ignore scripts/split_dataset.py --source $Source --seed $Seed --dry-run
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "`nPreview only. To write the split: add -Write"
    exit 0
}
if (Test-Path $Output) { throw "$Output exists already: delete it or pass -Output <new folder>" }
python -W ignore scripts/split_dataset.py --source $Source --output $Output --seed $Seed
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$zip = "$Output.zip"
if (Test-Path $zip) { throw "$zip exists already" }
Write-Host "Zipping to $zip ..."
tar -a -c -f $zip -C (Split-Path $Output -Parent) (Split-Path $Output -Leaf)   # Windows tar: fast, keeps the folder name
Write-Host "Done: $Output and $zip"
Write-Host "Upload:  scp -P 44065 `"$zip`" se-st126157@asl.ait.ac.th:~/"
Write-Host "Server:  mkdir -p ~/dataset_v3 && unzip -q ~/split_v3.zip -d ~/dataset_v3   (then SERVER_GUIDE.md section 16)"
