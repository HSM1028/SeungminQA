$ErrorActionPreference = 'Stop'
$pilotRoot = $PSScriptRoot
$executable = Join-Path $pilotRoot 'artifacts/seungminqa-studio/SeungminQA.exe'
if (-not (Test-Path -LiteralPath $executable)) {
    Push-Location $pilotRoot
    try {
        & dotnet restore SeungminQA.Pilot.slnx --locked-mode --nologo
        if ($LASTEXITCODE -ne 0) { throw 'Dependency restore failed.' }
        & dotnet publish src/SeungminQA.Pilot.Studio/SeungminQA.Pilot.Studio.csproj -c Release --no-restore -o artifacts/seungminqa-studio --nologo
        if ($LASTEXITCODE -ne 0) { throw 'Publish failed.' }
    } finally { Pop-Location }
}
# The Studio is the interactive application the user is opening.
Start-Process -FilePath $executable -WorkingDirectory $pilotRoot -WindowStyle Normal
