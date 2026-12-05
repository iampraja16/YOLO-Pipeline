# Upload a Windows folder to the configured training server.
[CmdletBinding()]
param(
    [string]$Profile = 'jmto_lab',
    [switch]$DryRun
)
function Publish-DatasetUpload {
    param([string]$SshPath, [string]$Remote, [string]$Staging, [string]$Destination, [string]$Identifier)
    foreach ($folder in @($Staging, $Destination)) {
        if ($folder -notmatch '^/[A-Za-z0-9_./-]+$' -or $folder.Split('/') -contains '..') {
            throw 'Invalid remote upload path.'
        }
    }
    if ($Identifier -notmatch '^[a-f0-9]{32}$') { throw 'Invalid upload identifier.' }
    $marker = "YOLO_UPLOAD_OK:$Identifier"
    $command = "set -eu; test -d '$Staging'; test ! -e '$Destination'; mv -T -- '$Staging' '$Destination'; test -d '$Destination'; test ! -e '$Staging'; printf '%s\n' '$marker'"
    $response = @(& $SshPath $Remote $command)
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0 -or $response -notcontains $marker) {
        throw "Upload belum terverifikasi. Periksa folder sementara $Staging dan tujuan $Destination. Tidak perlu upload ulang sebelum diperiksa."
    }
}

$ErrorActionPreference = 'Stop'
if ($Profile -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid server profile name.' }
$profilePath = Join-Path $PSScriptRoot "deploy/server-profiles/$Profile.env"
$settings = @{}
foreach ($line in Get-Content -LiteralPath $profilePath) {
    if ($line -match '^([A-Z_]+)=(.*)$') { $settings[$matches[1]] = $matches[2].Trim() }
}
$serverUser = $settings['APP_USER']
$serverHost = $settings['SERVER_HOST']
$datasetRoot = $settings['DATASET_DIR']
if ($serverUser -notmatch '^[A-Za-z0-9_-]+$' -or $serverHost -notmatch '^[A-Za-z0-9.-]+$' -or $datasetRoot -notmatch '^/[A-Za-z0-9_./-]+$' -or $datasetRoot.Split('/') -contains '..') {
    throw 'Invalid server profile: check APP_USER, SERVER_HOST and DATASET_DIR.'
}
$remote = "${serverUser}@${serverHost}"
if ($DryRun) {
    Write-Output "Server: $remote"
    Write-Output "Dataset folder: $datasetRoot"
    Write-Output 'Transfer: OpenSSH scp; unique hidden staging folder; publish only after success.'
    return
}
$sshPath = (Get-Command ssh -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$scpPath = (Get-Command scp -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = 'Pilih folder dataset / gambar / ekspor CVAT untuk diupload'
try {
    if ($dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
        Write-Host 'Upload dibatalkan. Tidak ada file ditransfer.'
        return
    }
    $selected = $dialog.SelectedPath
} finally { $dialog.Dispose() }
$name = [IO.Path]::GetFileName($selected.TrimEnd('\')).Replace(' ', '_') -replace '[^A-Za-z0-9_-]', '_'
if (-not $name) { $name = 'dataset' }
$identifier = [Guid]::NewGuid().ToString('N')
$staging = "$datasetRoot/.upload-$identifier"
$destination = "$datasetRoot/${name}_$($identifier.Substring(0,12))"
& $sshPath $remote "mkdir -p $datasetRoot && mkdir $staging"
if ($LASTEXITCODE -ne 0) { throw 'Gagal membuat folder upload di server.' }
Write-Host "Mengupload $selected ..."
# Copy the contents, including hidden files, into the staging directory.
& $scpPath -r (Join-Path $selected '.') "${remote}:$staging/"
if ($LASTEXITCODE -ne 0) {
    throw "Upload gagal. Folder sementara $staging belum dipublikasikan; coba upload ulang."
}
Publish-DatasetUpload -SshPath $sshPath -Remote $remote -Staging $staging -Destination $destination -Identifier $identifier
Write-Host "Upload berhasil: $destination" -ForegroundColor Green
Write-Host 'Kembali ke TUI server, pilih Scan ulang lalu folder tersebut.'
