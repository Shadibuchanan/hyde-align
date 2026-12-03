$ErrorActionPreference = "Stop"
$scriptPath = Join-Path $PSScriptRoot "supervise.py"
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
    $_.CommandLine -like "*$scriptPath*"
}
if ($running) {
    Write-Output "Reader-size supervisor is already active."
    return
}
$options = @{
    FilePath = (Get-Command python.exe).Source
    WindowStyle = "Hidden"
    WorkingDirectory = $PSScriptRoot
    ArgumentList = @("-B", "-u", ('"' + $scriptPath + '"'))
    RedirectStandardOutput = (Join-Path $PSScriptRoot "supervisor.log")
    RedirectStandardError = (Join-Path $PSScriptRoot "supervisor-error.log")
    PassThru = $true
}
$process = Start-Process @options
Write-Output "Started reader-size supervisor PID $($process.Id)."
