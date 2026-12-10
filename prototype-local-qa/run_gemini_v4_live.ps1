<#
.SYNOPSIS
  Run gemini/arch-v4-subgoal live-game tests from an interactive Windows PowerShell.

.DESCRIPTION
  Enforces a single-instance OS mutex so two live sessions can never attach to the same game window
  simultaneously. Runs from the arch-v4-subgoal worktree with QA_SUBGOAL=1 and saves outputs under
  the shared artifacts/sessions/cyberpunk2077/ directory.

.EXAMPLE
  .\run_gemini_v4_live.ps1 -Seconds 300
  .\run_gemini_v4_live.ps1 -Mode dry_smoke -Seconds 10
#>
param(
    [ValidateSet('dry_smoke', 'mission_v4', 'mission_v4_no_slm')]
    [string]$Mode = 'mission_v4',
    [int]$Seconds = 300,
    [int]$Countdown = 5,
    [switch]$NoPauseAfter
)

$ErrorActionPreference = 'Stop'

$createdNew = $false
$mutex = New-Object System.Threading.Mutex($true, 'Local\SeungminQA_GeminiV4_Live', [ref]$createdNew)
if (-not $createdNew) {
    $mutex.Dispose()
    throw "Another gemini-v4 live runner is already running (mutex Local\SeungminQA_GeminiV4_Live busy)."
}

try {
    $MainRoot = 'C:\Users\hasun\MyWorkSpace\SeungminQA\prototype-local-qa'
    $WorktreeQa = 'C:\Users\hasun\MyWorkSpace\SeungminQA\.gemini-worktrees\arch-v4-subgoal\prototype-local-qa\qa'
    $Python = Join-Path $MainRoot '.venv\Scripts\python.exe'
    $SessionsDir = Join-Path $MainRoot 'artifacts\sessions\cyberpunk2077'

    if (-not (Test-Path $Python)) { throw "Venv python not found: $Python" }
    if (-not (Test-Path $WorktreeQa)) { throw "Worktree QA dir not found: $WorktreeQa" }

    try { (Get-Process -Id $PID).ProcessorAffinity = 4294901760 } catch {}

    $cp = Get-Process -Name 'Cyberpunk2077' -ErrorAction SilentlyContinue
    if (-not $cp) {
        throw "Cyberpunk2077.exe is not running. Start Cyberpunk 2077 first."
    }
    try { $cp.ProcessorAffinity = 4294901760 } catch {}
    Write-Host "[v4-live] Attached Cyberpunk2077 pid=$($cp.Id) title='$($cp.MainWindowTitle)'" -ForegroundColor Green

    $ts = Get-Date -Format 'yyyyMMdd-HHmmss'
    $outDir = Join-Path $SessionsDir "gemini-v4-$Mode-$ts"
    $env:PYTHONPATH = $WorktreeQa
    $env:QA_SUBGOAL = '1'
    $env:QA_SERVO = '1'
    $env:QA_FLOOR_EXPLORE = '0'

    $cliArgs = @('-m', 'agent', 'run', '--game', 'cyberpunk2077', '--seconds', "$Seconds", '--no-probe', '--out', $outDir)
    switch ($Mode) {
        'dry_smoke' {
            $cliArgs = @('-m', 'agent', 'run', '--game', 'cyberpunk2077', '--seconds', "$Seconds", '--dry-input', '--no-slm', '--no-probe', '--no-perf', '--out', $outDir)
        }
        'mission_v4_no_slm' {
            $cliArgs += @('--no-slm')
        }
    }

    Write-Host "[v4-live] Mode=$Mode | Seconds=$Seconds | Out=$outDir" -ForegroundColor Cyan
    Write-Host "[v4-live] Flags: QA_SUBGOAL=$env:QA_SUBGOAL QA_SERVO=$env:QA_SERVO" -ForegroundColor Yellow

    if ($Mode -ne 'dry_smoke' -and $Countdown -gt 0) {
        Write-Host "[v4-live] ${Countdown}s countdown (emergency stop: F8)..." -ForegroundColor Magenta
        for ($s = $Countdown; $s -ge 1; $s--) {
            Write-Host "  $s..." -ForegroundColor Yellow
            Start-Sleep -Seconds 1
        }
    }

    Push-Location $WorktreeQa
    try {
        & $Python @cliArgs | Out-Host
        $code = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    Write-Host "[v4-live] Finished (exit=$code) -> $outDir\summary.json" -ForegroundColor Green

    if (-not $NoPauseAfter -and $Mode -ne 'dry_smoke') {
        Write-Host "[v4-live] Sending single Esc to pause game..." -ForegroundColor Cyan
        Push-Location $WorktreeQa
        try {
            & $Python -m agent.spikes.esc_once --game cyberpunk2077
        } catch {
            Write-Warning "esc_once failed: $_"
        } finally {
            Pop-Location
        }
    }

    exit $code
} finally {
    try { $mutex.ReleaseMutex() } catch {}
    $mutex.Dispose()
}
