; Instalador de RatPoseID (Inno Setup 6: https://jrsoftware.org/isinfo.php)
[Setup]
AppId=RatPoseID
AppName=RatPoseID
AppVersion=0.1.0
AppPublisher=Centro de Investigacion en Neurociencias, Universidad de Costa Rica
DefaultDirName={autopf}\RatPoseID
DefaultGroupName=RatPoseID
UsePreviousGroup=no
OutputDir=instalador
OutputBaseFilename=RatPoseID_instalador
Compression=lzma2/ultra64
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
[Languages]
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "portuguese"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"
[Files]
Source: "dist\RatPoseID\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{group}\RatPoseID"; Filename: "{app}\RatPoseID.exe"
Name: "{autodesktop}\RatPoseID"; Filename: "{app}\RatPoseID.exe"; Tasks: desktopicon
[Run]
Filename: "{app}\RatPoseID.exe"; Description: "{cm:LaunchProgram,RatPoseID}"; Flags: nowait postinstall skipifsilent
