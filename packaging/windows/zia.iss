; Inno Setup script: ZIA installer with .zia file association.
; Built by CI:  ISCC.exe /DAppVersion=1.0.0 packaging\windows\zia.iss

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{6F1C9A52-3D7B-4E7A-9C1E-2A5B7D0E9F11}
AppName=ZIA - Universal AI Compression
AppVersion={#AppVersion}
AppPublisher=ZIA project
DefaultDirName={autopf}\ZIA
DefaultGroupName=ZIA
OutputDir=..\..\dist
OutputBaseFilename=ZIA-Setup-{#AppVersion}
SetupIconFile=..\..\assets\icon.ico
UninstallDisplayIcon={app}\ZIA.exe
ChangesAssociations=yes
ChangesEnvironment=yes
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesInstallIn64BitMode=x64compatible

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked
Name: "addtopath"; Description: "Add the 'zia' command to PATH"; Flags: unchecked

[Files]
Source: "..\..\dist\ZIA.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\dist\zia-cli.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\assets\icon.ico"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\ZIA"; Filename: "{app}\ZIA.exe"
Name: "{autodesktop}\ZIA"; Filename: "{app}\ZIA.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.zia"; ValueType: string; ValueName: ""; ValueData: "ZIA.Archive"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\ZIA.Archive"; ValueType: string; ValueName: ""; ValueData: "ZIA compressed AI model"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\ZIA.Archive\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\icon.ico"
Root: HKA; Subkey: "Software\Classes\ZIA.Archive\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\ZIA.exe"" ""%1"""
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Tasks: addtopath; Check: NeedsAddPath(ExpandConstant('{app}'))

[Run]
Filename: "{app}\ZIA.exe"; Description: "Launch ZIA"; Flags: nowait postinstall skipifsilent

[Code]
function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + Uppercase(Param) + ';', ';' + Uppercase(OrigPath) + ';') = 0;
end;
