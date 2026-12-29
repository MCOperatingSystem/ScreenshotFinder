# Builds out\screenshotfinder-VERSION-windows-setup.exe (GitHub Actions, windows-latest), or
# out\screenshotfinder-VERSION-windows-arm64-setup.exe on a PC with an ARM processor (windows-11-arm):
# PyInstaller makes the program, Inno Setup its installer.
param([string]$Version = "0.0.0")
$ErrorActionPreference = "Stop"
$arm = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -eq "Arm64"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")
python -m pip install --disable-pip-version-check pyinstaller pillow PyQt6 numpy pillow scipy cloudpickle
if ($LASTEXITCODE -ne 0) { throw "pip failed" }
Set-Content -Path VERSION -Value $Version -NoNewline

python -m PyInstaller --noconfirm --clean --distpath dist --workpath build-win packaging\windows\app.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
if ($env:MCOS_SIGN) { & $env:MCOS_SIGN "dist\ScreenshotFinder" }
$iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) { choco install innosetup -y --no-progress }
$for = if ($arm) { "/DArm64" } else { "/DX64" }
$sign = if ($env:MCOS_ISCC) { @("/DSign", $env:MCOS_ISCC) } else { @() }
& $iscc @sign "/DAppVersion=$Version" $for packaging\windows\app.iss
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
Get-ChildItem out
