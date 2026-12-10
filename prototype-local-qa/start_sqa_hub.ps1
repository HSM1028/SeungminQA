<#
.SYNOPSIS
  Start SeungminQA Live Hub (Standalone 1-Click Local Web UI + Streamable HTTP MCP).

.DESCRIPTION
  Launches agent.service.live_hub strictly on 127.0.0.1 using the main checkout venv Python
  and the arch-v3-worldmodel worktree QA codebase, sharing artifacts/sessions with the main workspace.

.EXAMPLE
  .\start_sqa_hub.ps1
  .\start_sqa_hub.ps1 -Port 18765 -OpenBrowser
#>
param(
    [int]$Port = 18765,
    [string]$SessionsRoot = 'C:\Users\hasun\MyWorkSpace\SeungminQA\prototype-local-qa\artifacts\sessions',
    [switch]$OpenBrowser
)

$ErrorActionPreference = 'Stop'

$MainRoot = 'C:\Users\hasun\MyWorkSpace\SeungminQA\prototype-local-qa'
$Python = Join-Path $MainRoot '.venv\Scripts\python.exe'
$WorktreeQa = Join-Path $PSScriptRoot 'qa'

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Venv python not found: $Python"
}
if (-not (Test-Path -LiteralPath $WorktreeQa)) {
    throw "Worktree QA directory not found: $WorktreeQa"
}

$UiUrl = "http://127.0.0.1:$Port/"
$McpUrl = "http://127.0.0.1:$Port/mcp"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " SeungminQA Live Hub" -ForegroundColor Cyan
Write-Host " Standalone UI : $UiUrl" -ForegroundColor Green
Write-Host " MCP Endpoint  : $McpUrl" -ForegroundColor Yellow
Write-Host " QA Dir        : $WorktreeQa" -ForegroundColor Gray
Write-Host " Sessions Root : $SessionsRoot" -ForegroundColor Gray
Write-Host "==========================================================" -ForegroundColor Cyan

$env:PYTHONPATH = $WorktreeQa

if ($OpenBrowser) {
    try {
        Start-Process $UiUrl | Out-Null
    } catch {
        Write-Warning "Could not open browser automatically: $_"
    }
}

Push-Location $WorktreeQa
try {
    & $Python -m agent.service.live_hub `
        --host 127.0.0.1 `
        --port $Port `
        --qa-dir $WorktreeQa `
        --sessions-root $SessionsRoot `
        --python $Python
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
