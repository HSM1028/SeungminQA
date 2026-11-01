param([Parameter(Mandatory=$true)][string]$Catalog)
$ErrorActionPreference = 'Stop'
$pilotRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$catalogPath = [IO.Path]::GetFullPath($Catalog)
if (-not (Test-Path -LiteralPath (Join-Path $catalogPath 'catalog.db') -PathType Leaf)) { throw 'Prepared catalog.db not found. Run Prepare.ps1 first.' }
$appPath = Join-Path $pilotRoot 'artifacts/seungminqa-pixel/SeungminQA.exe'
if (-not (Test-Path -LiteralPath $appPath -PathType Leaf)) { throw 'Pixel Studio publish is missing.' }
# Opens only the requested Studio catalog. It does not launch the CGW Player.
$startInfo = [Diagnostics.ProcessStartInfo]::new($appPath)
$startInfo.UseShellExecute = $false
$startInfo.WorkingDirectory = $pilotRoot
$startInfo.WindowStyle = [Diagnostics.ProcessWindowStyle]::Normal
$startInfo.ArgumentList.Add('--data')
$startInfo.ArgumentList.Add($catalogPath)
[Diagnostics.Process]::Start($startInfo) | Out-Null
