# Install an opt-in desktop shortcut independently of the in-folder launcher.
param(
    [string]$AppFolder = (Split-Path -Parent $PSScriptRoot),
    [string]$Runtime = $env:CELLMATCHR_WINDOWS_RUNTIME
)

$ErrorActionPreference = 'Stop'
if (!$Runtime) { $Runtime = Join-Path "$env:SystemDrive\" 'CellMatchR' }
$python = Join-Path $Runtime 'CellMatchR-win-env\python.exe'
$AppFolder = (Get-Item -LiteralPath $AppFolder).FullName
$icon = Join-Path $AppFolder 'scripts\CellMatchR.ico'
foreach ($file in @($python, $icon, (Join-Path $AppFolder 'run-windows.cmd'))) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file. Run setup first." }
}
if ((Get-Content -LiteralPath (Join-Path $AppFolder '.git\HEAD') -Raw).Trim() -ne 'ref: refs/heads/main') {
    throw 'Choose the separate CellMatchR main clone for the desktop shortcut.'
}

$directory = Join-Path $env:LOCALAPPDATA 'CellMatchR\Launcher'
New-Item -Path $directory -ItemType Directory -Force | Out-Null
$helper = Join-Path $directory 'windows_desktop.py'
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'windows_desktop.py') -Destination $helper -Force
$path = Join-Path ([Environment]::GetFolderPath('Desktop')) 'CellMatchR.lnk'
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($path)
$shortcut.TargetPath = $python
$shortcut.WorkingDirectory = $directory
$shortcut.Arguments = '-IB "' + $helper + '" "' + $AppFolder + '"'
$shortcut.IconLocation = "$icon,0"
$shortcut.Description = "Check for published updates and open CellMatchR main in $AppFolder"
$shortcut.Save()
Write-Host "Desktop shortcut: $path"
Write-Host "Published app: $AppFolder"
