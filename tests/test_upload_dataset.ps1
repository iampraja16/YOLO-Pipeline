# Test the publication function without SSH connections or the Windows dialog.
$ErrorActionPreference = 'Stop'
$scriptPath = Join-Path $PSScriptRoot '../upload-dataset.ps1'
$tokens = $null
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path $scriptPath), [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count) { throw $parseErrors[0] }
$definition = $ast.Find({param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Publish-DatasetUpload'}, $true)
. ([scriptblock]::Create($definition.Extent.Text))
$identifier = ('a' * 32)
$arguments = @{SshPath='Invoke-FakeSsh'; Remote='user@server'; Staging='/datasets/.upload-test'; Destination='/datasets/09_test'; Identifier=$identifier}
function Invoke-FakeSsh {
    param($Remote, $Command)
    $script:observedCommand = $Command
    if ($script:mode -eq 'success') { $global:LASTEXITCODE=0; "YOLO_UPLOAD_OK:$identifier" }
    elseif ($script:mode -eq 'failure') { $global:LASTEXITCODE=1 }
    else { $global:LASTEXITCODE=0; 'Unrelated shell startup output' }
}
foreach ($mode in @('missing-marker','failure','success')) {
    $script:mode=$mode
    $failed=$false
    try { Publish-DatasetUpload @arguments } catch { $failed=$true }
    if (($mode -eq 'success') -eq $failed) { throw "Unexpected result: $mode" }
    Write-Output "PASS: $mode"
}
if ($script:observedCommand -notlike "*test -d '/datasets/09_test'*test ! -e '/datasets/.upload-test'*printf*") {
    throw 'Publication must verify destination and staging before acknowledgment.'
}
Write-Output 'PASS: verification before success marker'
