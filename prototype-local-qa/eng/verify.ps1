param([switch]$WithLocalVision)
$ErrorActionPreference = 'Stop'
$pilotRoot = Split-Path $PSScriptRoot -Parent
Push-Location $pilotRoot
try {
    $evidence = Join-Path $pilotRoot ('artifacts/verify-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
    New-Item -ItemType Directory -Path $evidence -Force | Out-Null
    & dotnet restore SeungminQA.Pilot.slnx --locked-mode --nologo *> (Join-Path $evidence 'restore.log')
    if ($LASTEXITCODE -ne 0) { throw "Restore failed: $evidence" }
    & dotnet build SeungminQA.Pilot.slnx -c Release --no-restore --nologo *> (Join-Path $evidence 'build.log')
    if ($LASTEXITCODE -ne 0) { throw "Build failed: $evidence" }
    $tests = @('tests/SeungminQA.Pilot.Tests/bin/Release/net10.0-windows10.0.19041.0/SeungminQA.Pilot.Tests.dll', (Join-Path $evidence 'core'))
    if ($WithLocalVision) { $tests += '--vision' }
    & dotnet @tests *> (Join-Path $evidence 'core.log')
    if ($LASTEXITCODE -ne 0) { throw "Core checks failed: $evidence" }
    & dotnet src/SeungminQA.Pilot.Studio/bin/Release/net10.0-windows10.0.19041.0/SeungminQA.dll --ui-test --data (Join-Path $evidence 'ui') *> (Join-Path $evidence 'ui.log')
    if ($LASTEXITCODE -ne 0) { throw "GUI checks failed: $evidence" }
    & dotnet list SeungminQA.Pilot.slnx package --vulnerable --include-transitive --format json > (Join-Path $evidence 'package-audit.json')
    if ($LASTEXITCODE -ne 0) { throw "Package audit failed: $evidence" }
    $audit = Get-Content (Join-Path $evidence 'package-audit.json') -Raw | ConvertFrom-Json
    foreach ($project in $audit.projects) { foreach ($framework in $project.frameworks) {
        foreach ($package in @($framework.topLevelPackages) + @($framework.transitivePackages)) {
            if ($package.vulnerabilities.Count -gt 0) { throw "Vulnerable package: $($package.id)" }
        }
    } }
    Write-Output "PASS: $evidence"
} finally { Pop-Location }
