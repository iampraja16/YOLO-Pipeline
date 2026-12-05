# sync.ps1 — Upload kode ke server & Download hasil training dari server
# ============================================================
# UPLOAD (default):
#   .\sync.ps1              -> sync configs + scripts Python + src
#   .\sync.ps1 -All         -> sync semua file project + requirements.txt
#   .\sync.ps1 -ConfigOnly  -> sync configs saja (tercepat)
#
# DOWNLOAD:
#   .\sync.ps1 -Download    -> download hasil training dari server ke lokal
#
# --- Apa yang DIKIRIM vs TIDAK DIKIRIM -------------------------------------
# OK DIKIRIM   : configs/, src/.py, tests/.py, scripts/.py dan .sh
# NO TIDAK     : .exe, .bat, .ps1 (venv Windows -- tidak berguna di Linux)
# NO TIDAK     : __pycache__/, *.pyc (bytecode Windows -- tidak kompatibel Linux)
# NO TIDAK     : runs/, *.pt, *.onnx (output training -- tidak perlu ke server)
# ---------------------------------------------------------------------------

param (
    [switch]$All,
    [switch]$ConfigOnly,
    [switch]$Download,
    [string]$RunName = "run_001"   # nama folder eksperimen, misal: run_001, run_002
)

# --- Konfigurasi -- sesuaikan di sini --------------------------------------
$SERVER = "jmto_lab@172.16.70.204"
$REMOTE = "~/projects/YOLO-Pipeline"
$LOCAL  = $PSScriptRoot                 # otomatis = folder tempat script ini berada
# ---------------------------------------------------------------------------

# ============================================================
# FUNGSI UPLOAD
# ============================================================

function Send-Dir($localPath, $remotePath) {
    $cleanLocal = $localPath.TrimEnd('\', '/')
    Write-Host "-> Syncing $cleanLocal ..." -ForegroundColor Cyan
    scp -r "$cleanLocal" "${SERVER}:${remotePath}"
}

function Send-File($localPath, $remotePath) {
    Write-Host "-> Sending $localPath ..." -ForegroundColor Cyan
    scp "$localPath" "${SERVER}:${remotePath}"
}

# Kirim folder BERSIH: exclude __pycache__ dan .pyc
function Send-DirClean($localPath, $remotePath) {
    $cleanLocal = $localPath.TrimEnd('\', '/')
    $dirName    = Split-Path $cleanLocal -Leaf

    Write-Host "-> Syncing (clean, no __pycache__) $cleanLocal ..." -ForegroundColor Cyan

    $tempBase = Join-Path $env:TEMP "yolo_sync_$(Get-Random)"
    $tempDir  = Join-Path $tempBase $dirName
    New-Item -ItemType Directory -Path $tempDir | Out-Null

    robocopy $cleanLocal $tempDir /E /XD __pycache__ /XF "*.pyc" | Out-Null
    scp -r "$tempBase\$dirName" "${SERVER}:${remotePath}"

    Remove-Item -Recurse -Force $tempBase
}

# Kirim HANYA file .py dan .sh dari scripts/
function Send-PythonScripts($localScriptsDir, $remoteScriptsDir) {
    Write-Host "-> Syncing Python scripts from $localScriptsDir ..." -ForegroundColor Cyan
    Get-ChildItem -Path $localScriptsDir -Filter "*.py" -File | ForEach-Object {
        scp $_.FullName "${SERVER}:${remoteScriptsDir}/$($_.Name)"
    }
    Get-ChildItem -Path $localScriptsDir -Filter "*.sh" -File | ForEach-Object {
        scp $_.FullName "${SERVER}:${remoteScriptsDir}/$($_.Name)"
    }
}

# ============================================================
# FUNGSI DOWNLOAD
# ============================================================

function Get-FromServer($remotePath, $localDest) {
    New-Item -ItemType Directory -Force $localDest | Out-Null
    Write-Host "<- Downloading $remotePath ..." -ForegroundColor Magenta
    scp -r "${SERVER}:${remotePath}" "$localDest"
}

function Get-FileFromServer($remotePath, $localDest) {
    $dir = Split-Path $localDest -Parent
    New-Item -ItemType Directory -Force $dir | Out-Null
    Write-Host "<- Downloading $remotePath ..." -ForegroundColor Magenta
    scp "${SERVER}:${remotePath}" "$localDest"
}

# ============================================================
# MAIN
# ============================================================

Write-Host ""
Write-Host "=====================================" -ForegroundColor Yellow
Write-Host "  YOLO-Pipeline Server Sync" -ForegroundColor Yellow
Write-Host "  Server: ${SERVER}" -ForegroundColor Yellow
Write-Host "=====================================" -ForegroundColor Yellow
Write-Host ""

if ($Download) {
    Write-Host "MODE: DOWNLOAD (server -> lokal)" -ForegroundColor Magenta
    Write-Host "Experiment: $RunName" -ForegroundColor Magenta
    Write-Host ""

    $DL = "$LOCAL\runs\$RunName"
    Write-Host "Semua artifact akan disimpan di: $DL" -ForegroundColor DarkGray
    Write-Host ""

    # 1. Pretrain outputs (plots, results.csv, dll)
    Get-FromServer "$REMOTE/runs/pretrain/run_001/" "$DL\pretrain"

    # 2. Finetune outputs
    Get-FromServer "$REMOTE/runs/finetune/run_001/" "$DL\finetune"

    # 3. Checkpoints pretrain & finetune
    Get-FileFromServer "$REMOTE/runs/checkpoints/pretrain/best.pt" "$DL\checkpoints\pretrain\best.pt"
    Get-FileFromServer "$REMOTE/runs/finetune/run_001/weights/best.pt" "$DL\checkpoints\finetune\best.pt"

    # 4. Hasil evaluasi holdout
    Get-FromServer "$REMOTE/runs/eval_results/" "$DL\eval_results"

    # 5. Export (ONNX dll) — jika sudah ada
    Get-FromServer "$REMOTE/runs/export/" "$DL\export"

    # 6. Regression gate report
    Get-FileFromServer "$REMOTE/regression_gate_report.json" "$DL\regression_gate_report.json"

    Write-Host ""
    Write-Host "Download selesai! File tersimpan di: $DL" -ForegroundColor Green

} elseif ($ConfigOnly) {
    Write-Host "MODE: UPLOAD (config only)" -ForegroundColor Cyan
    Write-Host ""
    Send-Dir "$LOCAL\configs" "$REMOTE/"

} elseif ($All) {
    Write-Host "MODE: UPLOAD (all)" -ForegroundColor Cyan
    Write-Host ""
    Send-Dir           "$LOCAL\configs"          "$REMOTE/"
    Send-DirClean      "$LOCAL\src"              "$REMOTE/"
    Send-DirClean      "$LOCAL\tests"            "$REMOTE/"
    Send-PythonScripts "$LOCAL\scripts"          "$REMOTE/scripts"
    Send-File          "$LOCAL\requirements.txt" "$REMOTE/requirements.txt"

} else {
    Write-Host "MODE: UPLOAD (default)" -ForegroundColor Cyan
    Write-Host ""
    Send-Dir           "$LOCAL\configs"          "$REMOTE/"
    Send-DirClean      "$LOCAL\src"              "$REMOTE/"
    Send-PythonScripts "$LOCAL\scripts"          "$REMOTE/scripts"
}

Write-Host ""
Write-Host "Selesai!" -ForegroundColor Green
Write-Host ""

if (-not $Download) {
    Write-Host "Jika requirements.txt berubah, jalankan di server:" -ForegroundColor DarkGray
    Write-Host "  pip install -r requirements.txt" -ForegroundColor DarkGray
    Write-Host ""
    Write-Host "Untuk download hasil training:" -ForegroundColor DarkGray
    Write-Host "  .\sync.ps1 -Download                  # simpan ke downloads\run_001\" -ForegroundColor DarkGray
    Write-Host "  .\sync.ps1 -Download -RunName run_002 # simpan ke downloads\run_002\" -ForegroundColor DarkGray
    Write-Host ""
}
