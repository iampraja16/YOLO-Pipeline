#!/usr/bin/env pwsh
# make.ps1 — Interactive YOLO training wizard for YOLO-Pipeline
# ─────────────────────────────────────────────────────────────────────────────
# Usage:
#   .\make.ps1              -> full interactive wizard (upload + train + pull)
#   .\make.ps1 -Pull        -> only pull latest output for a project
#   .\make.ps1 -SyncCode    -> only sync code (no dataset, no train)
# ─────────────────────────────────────────────────────────────────────────────

param (
    [switch]$Pull,
    [switch]$SyncCode
)

# ─── Config ──────────────────────────────────────────────────────────────────
$SERVER       = "jmto_lab@172.17.17.18"
$REMOTE_HOME  = "/home/jmto_lab"
$REMOTE_CODE  = "$REMOTE_HOME/projects/YOLO-Pipeline"
$REMOTE_DATA  = "$REMOTE_HOME/datasets"
$REMOTE_OUT   = "$REMOTE_HOME/projects/YOLO-Pipeline/output"
$LOCAL_ROOT   = $PSScriptRoot
$LOCAL_OUT    = "$LOCAL_ROOT\output"

function To-WslPath([string]$winPath) {
    $p = $winPath.Trim().Replace('\', '/')
    if ($p -match '^([A-Za-z]):(.*)$') {
        $drive = $matches[1].ToLower()
        $rest  = $matches[2]
        return "/mnt/$drive$rest"
    }
    return $p
}

# WSL path of this script's directory (used to locate bash scripts)
$WSL_ROOT = To-WslPath $LOCAL_ROOT

# ─── Helpers ─────────────────────────────────────────────────────────────────
function Write-Header([string]$msg) {
    Write-Host ""
    Write-Host "===========================================" -ForegroundColor Yellow
    Write-Host "  $msg" -ForegroundColor Yellow
    Write-Host "===========================================" -ForegroundColor Yellow
    Write-Host ""
}

function Ask([string]$prompt, [string]$default = "") {
    if ($default) { $label = "$prompt [$default]" } else { $label = $prompt }
    $answer = Read-Host $label
    if (-not $answer -and $default) { return $default }
    return $answer.Trim()
}

function AskYN([string]$prompt, [bool]$defaultYes = $false) {
    if ($defaultYes) {
        $r = Read-Host "$prompt [Y/n]"
        if (-not $r) { return $true }
        return ($r -notmatch '^[nN]')
    } else {
        $r = Read-Host "$prompt [y/N]"
        return ($r -match '^[yY]')
    }
}

function Invoke-SSH([string]$cmd) {
    # & forces PowerShell to call the ssh binary, not this function recursively
    & ssh -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 $SERVER $cmd
}

function Sync-Code {
    Write-Host "-> Syncing code to server..." -ForegroundColor Cyan
    # Delegate to bash script — rsync runs in WSL where PATH is fully loaded
    wsl -d Ubuntu bash "$WSL_ROOT/scripts/rsync_code.sh" "$SERVER" "$REMOTE_CODE"
}

function Sync-Dataset([string]$localWinPath, [string]$remoteDestPath) {
    Write-Host "-> Syncing dataset to server ($remoteDestPath)..." -ForegroundColor Cyan
    $wslLocal = To-WslPath $localWinPath
    wsl -d Ubuntu bash "$WSL_ROOT/scripts/rsync_dataset.sh" "$wslLocal" "$SERVER" "$remoteDestPath"
}

function Pull-FromServer([string]$remote, [string]$local) {
    New-Item -ItemType Directory -Force $local | Out-Null
    $wslLocal = To-WslPath $local
    wsl -d Ubuntu bash -c "rsync -avz --delete '${SERVER}:${remote}/' '$wslLocal/'"
}

# ─── Known YOLO model weights from Ultralytics ───────────────────────────────
# ponytail: static list — update when Ultralytics adds new major versions.
$YOLO_DETECT_MODELS = @(
    "yolov8n","yolov8s","yolov8m","yolov8l","yolov8x",
    "yolov9t","yolov9s","yolov9m","yolov9c","yolov9e",
    "yolov10n","yolov10s","yolov10m","yolov10b","yolov10l","yolov10x",
    "yolo11n","yolo11s","yolo11m","yolo11l","yolo11x",
    "yolo12n","yolo12s","yolo12m","yolo12l","yolo12x",
    "yolo26n","yolo26s","yolo26m","yolo26l","yolo26x"
)
$YOLO_SEG_MODELS = @(
    "yolov8n-seg","yolov8s-seg","yolov8m-seg","yolov8l-seg","yolov8x-seg",
    "yolo11n-seg","yolo11s-seg","yolo11m-seg","yolo11l-seg","yolo11x-seg",
    "yolo12n-seg","yolo12s-seg","yolo12m-seg","yolo12l-seg","yolo12x-seg",
    "yolo26n-seg","yolo26s-seg","yolo26m-seg","yolo26l-seg","yolo26x-seg"
)

function Validate-YoloModel([string]$name, [string]$task) {
    $name = $name.Trim().ToLower() -replace '\.pt$',''
    if ($task -eq "detect" -and $YOLO_DETECT_MODELS -contains $name) { return "$name.pt" }
    if ($task -eq "segment" -and $YOLO_SEG_MODELS -contains $name)  { return "$name.pt" }
    return $null
}

# ─── Step: list existing projects on server ───────────────────────────────────
function Get-RemoteProjects {
    $raw = Invoke-SSH "ls $REMOTE_OUT 2>/dev/null || echo '__none__'"
    if (-not $raw -or $raw -match '__none__') { return @() }
    return ($raw -split "`n" | Where-Object { $_.Trim() -ne "" })
}

# ─── Step: patch configs for a project ───────────────────────────────────────
function Patch-Config(
    [string]$projectName, [string]$datasetName, [string]$weights,
    [string]$task, [int]$epochs, [string]$stage,
    [string]$nc, [string]$classNames
) {
    $dataYaml  = "$LOCAL_ROOT\configs\data.yaml"
    $trainYaml = "$LOCAL_ROOT\configs\training.yaml"
    $envYaml   = "$LOCAL_ROOT\configs\environment\on_prem.yaml"

    $data = Get-Content $dataYaml -Raw
    $data = $data -replace 'nc:\s*\d+',  "nc: $nc"
    $data = $data -replace 'names:.*',   "names: [$classNames]"
    Set-Content $dataYaml $data

    $train = Get-Content $trainYaml -Raw
    $train = $train -replace 'experiment_name:\s*\S+', "experiment_name: $projectName"
    $train = $train -replace 'stage:\s*\S+',           "stage: $stage"
    $train = $train -replace 'epochs:\s*\d+',          "epochs: $epochs"
    if ($stage -eq "pretrain") {
        $train = $train -replace '(?<=pretrain:\s*\r?\n\s*source_weights:\s*)\S+', $weights
    } else {
        $train = $train -replace '(?<=finetune:\s*\r?\n\s*source_weights:\s*)\S+', $weights
    }
    Set-Content $trainYaml $train

    $env = Get-Content $envYaml -Raw
    $env = $env -replace 'base_data_dir:\s*\S+',   "base_data_dir: $REMOTE_DATA/$datasetName"
    $env = $env -replace 'base_output_dir:\s*\S+',  "base_output_dir: $REMOTE_OUT/$projectName"
    $env = $env -replace 'checkpoint_dir:\s*\S+',   "checkpoint_dir: $REMOTE_OUT/$projectName/checkpoints"
    $env = $env -replace 'log_dir:\s*\S+',          "log_dir: $REMOTE_OUT/$projectName/logs"
    Set-Content $envYaml $env

    Write-Host "  Config patched: project=$projectName dataset=$datasetName weights=$weights stage=$stage" -ForegroundColor DarkGray
}

# ─── PULL MODE ────────────────────────────────────────────────────────────────
if ($Pull) {
    Write-Header "Pull Training Output"
    $projects = Get-RemoteProjects
    if ($projects.Count -eq 0) {
        Write-Host "No projects found at $REMOTE_OUT" -ForegroundColor Red; exit 1
    }
    Write-Host "Existing projects:" -ForegroundColor Cyan
    $projects | ForEach-Object { Write-Host "  - $_" }
    $project   = Ask "Project to pull"
    $localDest = "$LOCAL_OUT\$project"
    Write-Host "<- Downloading $REMOTE_OUT/$project ..." -ForegroundColor Magenta
    Pull-FromServer "$REMOTE_OUT/$project" $localDest
    Write-Host "Done. Saved to: $localDest" -ForegroundColor Green
    exit 0
}

# ─── SYNC CODE ONLY ───────────────────────────────────────────────────────────
if ($SyncCode) {
    Sync-Code
    Write-Host "Done." -ForegroundColor Green
    exit 0
}

# =============================================================================
# FULL INTERACTIVE WIZARD
# =============================================================================
Write-Header "YOLO-Pipeline Training Wizard"

# ─── [1/6] PROJECT ────────────────────────────────────────────────────────────
Write-Host "[1/6] PROJECT" -ForegroundColor Cyan
$existingProjects = Get-RemoteProjects
if ($existingProjects.Count -gt 0) {
    Write-Host "Existing projects on server:" -ForegroundColor DarkGray
    $existingProjects | ForEach-Object { Write-Host "  - $_" -ForegroundColor DarkGray }
}
$projectName = Ask "Project name (new or existing)"
if (-not $projectName) { Write-Host "Project name required." -ForegroundColor Red; exit 1 }
# Sanitize: replace chars unsafe in bash/filesystem with dash
$projectName = $projectName -replace '[&\s/\\:;|<>]', '-'
Write-Host "  Project name (sanitized): $projectName" -ForegroundColor DarkGray

# ─── [2/6] DATASET ────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "[2/6] DATASET" -ForegroundColor Cyan

$remoteDatasets = (Invoke-SSH "ls $REMOTE_DATA 2>/dev/null || echo '__none__'") -split "`n" |
    Where-Object { $_.Trim() -ne "" -and $_ -ne "__none__" }

if ($remoteDatasets.Count -gt 0) {
    Write-Host "Datasets on server:" -ForegroundColor DarkGray
    $remoteDatasets | ForEach-Object { Write-Host "  - $_" -ForegroundColor DarkGray }
}

$useExisting = $false
if ($remoteDatasets.Count -gt 0) { $useExisting = AskYN "Use an existing dataset on server?" }

if ($useExisting) {
    $datasetName = Ask "Dataset name (from list above)"
    $datasetName = $datasetName -replace '[&\s/\\:;|<>]', '-'
} else {
    $localDataset = Ask "Local dataset path (absolute)"
    if (-not (Test-Path $localDataset)) {
        Write-Host "Path not found: $localDataset" -ForegroundColor Red; exit 1
    }
    $defaultDatasetName = (Split-Path $localDataset -Leaf) -replace '[&\s/\\:;|<>]', '-'
    $datasetName = Ask "Dataset name on server" $defaultDatasetName
    $datasetName = $datasetName -replace '[&\s/\\:;|<>]', '-'
    Write-Host "  Dataset name on server (sanitized): $datasetName" -ForegroundColor DarkGray
    Sync-Dataset $localDataset "$REMOTE_DATA/$datasetName"
    Write-Host "  Dataset synced." -ForegroundColor Green
}

$nc = ""
$classNames = ""

# Auto-detect from local dataset if available
if (-not $useExisting -and (Test-Path $localDataset)) {
    $candidates = @("$localDataset\data.yaml", "$localDataset\dataset.yaml", "$localDataset\data.yml")
    foreach ($c in $candidates) {
        if (Test-Path $c) {
            $rawYaml = Get-Content $c -Raw
            if ($rawYaml -match 'nc:\s*(\d+)') { $nc = $matches[1] }
            if ($rawYaml -match 'names:\s*\[(.*?)\]') {
                $classNames = $matches[1]
            } elseif ($rawYaml -match 'names:\r?\n((?:\s*-\s*.*\r?\n?)+)') {
                $lines = ($matches[1] -split "`r?`n") | Where-Object { $_ -match '^\s*-\s*(.+)$' } | ForEach-Object {
                    ($_ -replace '^\s*-\s*["'']?', '') -replace '["'']?\s*$', ''
                }
                $classNames = ($lines -join ", ")
            }
            if ($nc -and $classNames) {
                Write-Host "  Auto-detected from $c -> nc: $nc, names: [$classNames]" -ForegroundColor Green
                break
            }
        }
    }
} elseif ($useExisting) {
    # Try reading from server
    # SSH returns one PowerShell object per output line; join to a scalar string
    # so -match populates $Matches (array -match only returns matching elements).
    $remoteYaml = (Invoke-SSH "cat $REMOTE_DATA/$datasetName/data.yaml 2>/dev/null || cat $REMOTE_DATA/$datasetName/dataset.yaml 2>/dev/null") -join "`n"
    if ($remoteYaml) {
        if ($remoteYaml -match 'nc:\s*(\d+)') { $nc = $matches[1] }
        if ($remoteYaml -match 'names:\s*\[(.*?)\]') {
            $classNames = $matches[1]
        } elseif ($remoteYaml -match 'names:\r?\n((?:\s*-\s*.*\r?\n?)+)') {
            $lines = ($matches[1] -split "`r?`n") | Where-Object { $_ -match '^\s*-\s*(.+)$' } | ForEach-Object {
                ($_ -replace '^\s*-\s*["'']?', '') -replace '["'']?\s*$', ''
            }
            $classNames = ($lines -join ", ")
        }
        if ($nc -and $classNames) {
            Write-Host "  Auto-detected from server dataset -> nc: $nc, names: [$classNames]" -ForegroundColor Green
        }
    }
}

# Fallback only if auto-detection couldn't find YAML
if (-not $nc) {
    $nc = Ask "Number of classes" "1"
}
if (-not $classNames) {
    $classNames = Ask "Class names (comma-separated)" "object"
}

# ─── [3/6] MODEL ──────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "[3/6] MODEL" -ForegroundColor Cyan
Write-Host "Task type:"
Write-Host "  1) Object Detection"
Write-Host "  2) Instance Segmentation"
$taskChoice = Ask "Choose [1/2]" "1"
$task = if ($taskChoice -eq "2") { "segment" } else { "detect" }

Write-Host ""
Write-Host "Common models (task=$task):" -ForegroundColor DarkGray
if ($task -eq "detect") {
    Write-Host "  yolo26n / yolo26s / yolo26m / yolo26l / yolo26x" -ForegroundColor DarkGray
    Write-Host "  yolo11n / yolo11s / yolo11m / yolo11l / yolo11x" -ForegroundColor DarkGray
    Write-Host "  yolov8n / yolov8s / yolov8m / yolov8l / yolov8x" -ForegroundColor DarkGray
} else {
    Write-Host "  yolo26n-seg / yolo26s-seg / yolo26m-seg / yolo26l-seg / yolo26x-seg" -ForegroundColor DarkGray
    Write-Host "  yolo11n-seg / yolo11s-seg / yolo11m-seg / yolo11l-seg / yolo11x-seg" -ForegroundColor DarkGray
    Write-Host "  yolov8n-seg / yolov8s-seg / yolov8m-seg / yolov8l-seg / yolov8x-seg" -ForegroundColor DarkGray
}

$weightsFile = ""
while (-not $weightsFile) {
    $modelInput  = Ask "Model name (e.g. yolo26m or yolo26m-seg)"
    $weightsFile = Validate-YoloModel $modelInput $task
    if (-not $weightsFile) {
        Write-Host "  '$modelInput' not recognized for task '$task'. Check spelling." -ForegroundColor Red
    }
}
Write-Host "  Using weights: $weightsFile" -ForegroundColor Green

# ─── [4/6] TRAINING ───────────────────────────────────────────────────────────
Write-Host ""
Write-Host "[4/6] TRAINING" -ForegroundColor Cyan

$stage = "pretrain"
if ($existingProjects -contains $projectName) {
    Write-Host "Project '$projectName' already exists. Choose mode:" -ForegroundColor DarkGray
    Write-Host "  1) Fine-tune: adjust hyperparameters (same dataset)"
    Write-Host "  2) Fine-tune: new dataset (transfer learning)"
    Write-Host "  3) Train from scratch (overwrite)"
    $ftChoice = Ask "Choose [1/2/3]" "1"
    if ($ftChoice -in @("1","2")) {
        $stage = "finetune"
        # Search dynamically for the latest best.pt checkpoint in project output
        $foundWeight = (Invoke-SSH "find $REMOTE_OUT/$projectName -name 'best.pt' 2>/dev/null | sort | tail -n 1").Trim()
        if ($foundWeight -and $foundWeight -ne "") {
            $weightsFile = $foundWeight
            Write-Host "  Found best.pt checkpoint: $weightsFile" -ForegroundColor Green
        } else {
            Write-Host "  No previous best.pt found in $REMOTE_OUT/$projectName, fallback to base model: $weightsFile" -ForegroundColor Yellow
        }
    }
}

$epochs = Ask "Epochs" "100"

# ─── [5/6] SUMMARY ────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "[5/6] SUMMARY" -ForegroundColor Cyan
Write-Host "  Project    : $projectName"
Write-Host "  Dataset    : $datasetName"
Write-Host "  Task       : $task"
Write-Host "  Weights    : $weightsFile"
Write-Host "  Stage      : $stage"
Write-Host "  Epochs     : $epochs"
Write-Host "  Classes    : $nc [$classNames]"
Write-Host ""

$ok = AskYN "Confirm and start?" $true
if (-not $ok) { Write-Host "Aborted." -ForegroundColor Red; exit 0 }

# ─── [6/6] EXECUTE ────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "[6/6] EXECUTE" -ForegroundColor Cyan

Patch-Config $projectName $datasetName $weightsFile $task ([int]$epochs) $stage $nc $classNames
Sync-Code

Invoke-SSH "mkdir -p $REMOTE_OUT/$projectName/checkpoints $REMOTE_OUT/$projectName/logs"

# Detect conda env: use project name match, else fallback to pothole-yolo or base
$condaRaw = Invoke-SSH "~/miniconda3/bin/conda env list 2>/dev/null | grep -o '^\S*'"
$condaEnv = "pothole-yolo"
if ($condaRaw) {
    $match = ($condaRaw -split "`n" | Where-Object { $_ -match $projectName } | Select-Object -First 1)
    if ($match) { 
        $condaEnv = $match.Trim() 
    } elseif ($condaRaw -match "pothole-yolo") {
        $condaEnv = "pothole-yolo"
    } else {
        $condaEnv = "base"
    }
}
Write-Host "  Conda env: $condaEnv" -ForegroundColor DarkGray

$hasTrain = Invoke-SSH "test -f $REMOTE_CODE/scripts/train.py && echo 1 || echo 0"

if ($hasTrain -and $hasTrain.Trim() -eq "1") {
    $trainCmd = "python scripts/train.py --env on_prem --stage $stage --project $projectName 2>&1 | tee $REMOTE_OUT/$projectName/train.log"
} else {
    $trainCmd = "python -c `"from src.training.trainer import PotholeTrainer; t = PotholeTrainer('configs/training.yaml','configs/environment/on_prem.yaml'); t.run()`" 2>&1 | tee $REMOTE_OUT/$projectName/train.log"
}

# Wrap training in tmux session so disconnects / Ctrl+C do not kill training
$tmuxSession = "train-$projectName"
$remoteExec = "source ~/miniconda3/bin/activate $condaEnv && cd $REMOTE_CODE && $trainCmd"

Write-Host "-> Launching training in background tmux session: $tmuxSession" -ForegroundColor Cyan
Write-Host "   Log file: $REMOTE_OUT/$projectName/train.log" -ForegroundColor DarkGray

# Clean kill old session, start fresh bash in tmux, and send the train command
$tmuxLaunchCmd = "tmux has-session -t $tmuxSession 2>/dev/null && exit 1; tmux new-session -d -s $tmuxSession bash; tmux send-keys -t $tmuxSession '$remoteExec' C-m"
Invoke-SSH "$tmuxLaunchCmd"

Start-Sleep -Seconds 1

Write-Host "Training started in background!" -ForegroundColor Green
Write-Host ""
Write-Host "Options:" -ForegroundColor Yellow
Write-Host "  1. Attach and monitor live logs (Ctrl+C here won't kill training if you detach with Ctrl+B then D)"
Write-Host "  2. Exit wizard now and pull later with: make pull PROJECT=$projectName"
Write-Host ""

$monitor = AskYN "Attach and monitor live training logs now?" $true
if ($monitor) {
    & ssh $SERVER -t "tmux attach-session -t $tmuxSession"
}

# ─── Auto-pull ────────────────────────────────────────────────────────────────
Write-Host ""
$doPull = AskYN "Pull output when ready?" $false
if ($doPull) {
    $localDest = "$LOCAL_OUT\$projectName"
    Write-Host "<- Downloading $REMOTE_OUT/$projectName ..." -ForegroundColor Magenta
    Pull-FromServer "$REMOTE_OUT/$projectName" $localDest
    Write-Host "Saved to: $localDest" -ForegroundColor Green
}

Write-Host ""
Write-Host "All done!" -ForegroundColor Green
Write-Host ""
Write-Host "Next commands:" -ForegroundColor DarkGray
Write-Host "  make pull PROJECT=$projectName   # pull output anytime later" -ForegroundColor DarkGray
Write-Host "  make sync                        # sync code only" -ForegroundColor DarkGray
