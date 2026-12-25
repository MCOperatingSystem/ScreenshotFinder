# Installs the built installer, opens the app like a person would, and removes it again.
$ErrorActionPreference = "Stop"
$setup = Get-ChildItem out\*-windows-setup.exe | Select-Object -First 1
$p = Start-Process $setup.FullName "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /LOG=$env:RUNNER_TEMP\setup.log" -PassThru -Wait
if ($p.ExitCode -ne 0) { Get-Content "$env:RUNNER_TEMP\setup.log"; throw "the installer failed: $($p.ExitCode)" }
$app = "$env:LOCALAPPDATA\Programs\ScreenshotFinder"
if (-not (Test-Path "$app\ScreenshotFinder.exe")) { $app = "$env:ProgramFiles\ScreenshotFinder" }
& "$app\screenshotfinder-cli.exe" --help
if ($LASTEXITCODE -ne 0) { throw "the command line doesn't start" }
$q = '{"algo":"next-int","region":{"x_min":0,"x_max":9,"y_min":0,"y_max":9,"z_min":0,"z_max":9},"textures":[],"offsets":[],"limit":1,"max_misses":0}'
$q | & "$app\_internal\tools\screenshotfinder-solve.exe" | Out-Null
if ($LASTEXITCODE -ne 0) { throw "the solver doesn't start" }
$p = Start-Process "$app\ScreenshotFinder.exe" -PassThru
$title = ""
for ($i = 0; $i -lt 60 -and -not $title; $i++) { Start-Sleep 1; $p.Refresh(); $title = $p.MainWindowTitle }
Start-Sleep 8
$p.Refresh()
# a look at it, in the log of pull requests (base64 of a .jpg)
if ($env:GITHUB_EVENT_NAME -eq "pull_request") {
  Add-Type -AssemblyName System.Windows.Forms, System.Drawing
  $b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
  $bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
  [System.Drawing.Graphics]::FromImage($bmp).CopyFromScreen(0, 0, 0, 0, $bmp.Size)
  $bmp.Save("$env:RUNNER_TEMP\look.jpg", [System.Drawing.Imaging.ImageFormat]::Jpeg)
  "PICTURE " + [Convert]::ToBase64String([IO.File]::ReadAllBytes("$env:RUNNER_TEMP\look.jpg"))
}
if ($p.HasExited) { throw "the app closed by itself: $($p.ExitCode)" }
Write-Host "Window: $($p.MainWindowTitle)"
if ($p.MainWindowTitle -notlike "*ScreenshotFinder*") { throw "the app's window didn't open" }
taskkill /F /T /PID $p.Id
Start-Sleep 2
$p = Start-Process "$app\unins000.exe" "/VERYSILENT /SUPPRESSMSGBOXES" -PassThru -Wait
if ($p.ExitCode -ne 0) { throw "removing it failed" }
Write-Host "Installed, opened and removed."
exit 0
