$ErrorActionPreference = "Stop"
$runner = (Get-Command python.exe).Source
& $runner -B (Join-Path $PSScriptRoot "fetch.py")
if ($LASTEXITCODE -ne 0) { throw "Artifact verification failed." }
& $runner -B (Join-Path $PSScriptRoot "experiment.py")
if ($LASTEXITCODE -ne 0) { throw "The frozen experiment differs." }
$options = @{
    FilePath = $runner
    WindowStyle = "Hidden"
    WorkingDirectory = $PSScriptRoot
    ArgumentList = @("-B", "-u", "worker.py")
    RedirectStandardOutput = (Join-Path $PSScriptRoot "worker.log")
    RedirectStandardError = (Join-Path $PSScriptRoot "worker-error.log")
    PassThru = $true
}
$worker = Start-Process @options
Write-Output "Started Qwen worker PID $($worker.Id)."
