param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$pilotRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0,8)
$output = Join-Path $pilotRoot "artifacts/cgw-rule-20260917/$stamp"
& $Python -X utf8 (Join-Path $PSScriptRoot 'doctor.py') --output (Join-Path $output 'doctor.json')
if ($LASTEXITCODE -ne 0) { throw 'Package/environment doctor failed. No catalog preparation performed.' }
& dotnet run --project (Join-Path $pilotRoot 'eng/CgwPreparation/CgwPreparation.csproj') -c Release -- $PSScriptRoot (Join-Path $output 'prepared')
if ($LASTEXITCODE -ne 0) { throw 'Preparation failed. Inspect output; no gameplay was started.' }
$target = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'target.json') -Raw -Encoding utf8 | ConvertFrom-Json
$runPath = [IO.Path]::GetFullPath((Join-Path $target.runRoot $stamp))
$launchPlan = [ordered]@{
    status = 'PREPARATION_ONLY_BLOCKED'
    processStarted = $false
    fileName = $target.executable
    workingDirectory = $target.workingDirectory
    useShellExecute = $false
    arguments = @($target.windowArguments) + @('-logFile', (Join-Path $runPath 'Player.log'))
    childEnvironment = @{ CKG_VERIFICATION_SAVE_ROOT = (Join-Path $runPath 'saves') }
    evidenceDirectory = $runPath
    evidenceSubdirectories = @('frames','video','input','reports')
    inputOwner = $null
    requiredBeforeLaunch = @('supported external runner', 'Steam authentication', 'interactive target and one input owner', 'PlayerPrefs and Steam state protection', 'capture and stop/release verification')
}
# This is a plan, never ProcessStartInfo.Start. Environment variables are not set in this shell.
$launchPlan | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $output 'launch-plan.NOT_EXECUTED.json') -Encoding utf8
Write-Output "Preparation output: $output"
Write-Output "Catalog: $(Join-Path $output 'prepared/catalog')"
Write-Output 'Gameplay readiness: BLOCKED. No Player/input/capture/model inference was started.'
