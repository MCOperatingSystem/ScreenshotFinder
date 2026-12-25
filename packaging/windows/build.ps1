# Builds out\screenshotfinder-VERSION-windows-setup.exe (GitHub Actions, windows-latest):
# PyInstaller makes the program, Inno Setup its installer.
param([string]$Version = "0.0.0")
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")
python -m pip install --disable-pip-version-check pyinstaller pillow PyQt6 numpy pillow scipy cloudpickle
if ($LASTEXITCODE -ne 0) { throw "pip failed" }
Set-Content -Path VERSION -Value $Version -NoNewline

python -m PyInstaller --noconfirm --clean --distpath dist --workpath build-win packaging\windows\app.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
$iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) { choco install innosetup -y --no-progress }
& $iscc "/DAppVersion=$Version" packaging\windows\app.iss
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
Get-ChildItem out
