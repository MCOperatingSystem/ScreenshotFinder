; Inno Setup: the Windows installer of ScreenshotFinder (built by build.ps1 in CI).
; Installs for the person who runs it, so Windows doesn't ask for an administrator.
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

#ifdef Arm64
  #define Arch "arm64"
  #define Suffix "-windows-arm64-setup"
#else
  #define Arch "x64compatible"
  #define Suffix "-windows-setup"
#endif

[Setup]
AppId={{2D936EC3-309D-59FE-B45B-C0EAEECFFB08}
AppName=ScreenshotFinder
AppVersion={#AppVersion}
AppPublisher=MC OS
AppPublisherURL=https://github.com/MCOperatingSystem/ScreenshotFinder
DefaultDirName={autopf}\ScreenshotFinder
DisableProgramGroupPage=yes
DisableDirPage=auto
OutputDir=..\..\out
OutputBaseFilename=screenshotfinder-{#AppVersion}{#Suffix}
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed={#Arch}
ArchitecturesInstallIn64BitMode={#Arch}
PrivilegesRequired=lowest
WizardStyle=modern
UninstallDisplayName=ScreenshotFinder
CloseApplications=force
RestartApplications=no
#ifdef Sign
SignTool=mcos
#endif

[Tasks]
Name: "desktopicon"; Description: "Put ScreenshotFinder on the desktop"; Flags: unchecked

[InstallDelete]
; an update must not leave the older version's files behind
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\..\dist\ScreenshotFinder\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\ScreenshotFinder"; Filename: "{app}\ScreenshotFinder.exe"
Name: "{autodesktop}\ScreenshotFinder"; Filename: "{app}\ScreenshotFinder.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ScreenshotFinder.exe"; Description: "Open ScreenshotFinder"; Flags: nowait postinstall skipifsilent
