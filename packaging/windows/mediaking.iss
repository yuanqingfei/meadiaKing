#ifndef MyAppVersion
  #define MyAppVersion "0.7.1"
#endif
#ifndef MyStageDir
  #define MyStageDir "..\..\dist\MediaKing-win-x64"
#endif
#ifndef MyDistDir
  #define MyDistDir "..\..\dist"
#endif

[Setup]
AppId={{8E4C7B2A-61D4-4F92-9A3E-5C0D81B7E450}
AppName=MediaKing
AppVersion={#MyAppVersion}
AppPublisher=MediaKing
DefaultDirName={autopf}\MediaKing
DefaultGroupName=MediaKing
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
OutputDir={#MyDistDir}
OutputBaseFilename=MediaKing-{#MyAppVersion}-win-x64-setup
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMADictionarySize=65536
WizardStyle=modern
UninstallDisplayIcon={app}\MediaKing.exe
DisableProgramGroupPage=yes
; The app stays in the tray and refuses a normal window close, so upgrades must force it.
CloseApplications=force
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; Remove libraries of the previous version. User data lives in %LOCALAPPDATA%\MediaKing and is not touched.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#MyStageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\MediaKing"; Filename: "{app}\MediaKing.exe"
Name: "{group}\MediaKing User Guide"; Filename: "{app}\使用说明.txt"
Name: "{autodesktop}\MediaKing"; Filename: "{app}\MediaKing.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\MediaKing.exe"; Description: "{cm:LaunchProgram,MediaKing}"; Flags: nowait postinstall skipifsilent
