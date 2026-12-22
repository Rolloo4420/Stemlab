; StemLab for Windows: per-user install (no administrator password), Start menu + desktop icon.
; Build: ISCC /DAppVersion=1.5 packaging\installer.iss   (after PyInstaller; WebView2 bootstrapper in build\)
#ifndef AppVersion
  #define AppVersion "1.5"
#endif

[Setup]
AppId={{6F0B7C1E-8D35-4C0B-9B0E-5E7C2A41D9F3}
AppName=StemLab
AppVersion={#AppVersion}
AppPublisher=StemLab
DefaultDirName={autopf}\StemLab
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableReadyPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
OutputDir=..\out
OutputBaseFilename=StemLab-Windows-Setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\StemLab.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
AppMutex=StemLabDesktopMutex
CloseApplications=yes

[InstallDelete]
; an update must not keep libraries of the old version
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\StemLab\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
Source: "..\build\MicrosoftEdgeWebview2Setup.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall

[Icons]
Name: "{autoprograms}\StemLab"; Filename: "{app}\StemLab.exe"
Name: "{autodesktop}\StemLab"; Filename: "{app}\StemLab.exe"

[Run]
Filename: "{tmp}\MicrosoftEdgeWebview2Setup.exe"; Parameters: "/silent /install"; StatusMsg: "Installing Microsoft WebView2 (needed once, uses the internet)..."; Check: NeedsWebView2
Filename: "{app}\StemLab.exe"; Description: "Open StemLab"; Flags: nowait postinstall skipifsilent

[Code]
function HasVersion(Root: Integer; Key: String): Boolean;
var v: String;
begin
  Result := RegQueryStringValue(Root, Key + '\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', v)
            and (v <> '') and (v <> '0.0.0.0');
end;

function NeedsWebView2: Boolean;
begin
  Result := not (HasVersion(HKLM32, 'SOFTWARE') or HasVersion(HKLM64, 'SOFTWARE') or HasVersion(HKCU, 'Software'));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    if DirExists(ExpandConstant('{localappdata}\StemLab')) then
      { the default, also for a silent uninstall, is to keep the data }
      if SuppressibleMsgBox('Also delete StemLab''s saved jobs and downloaded models?' + #13#10 +
                            'Files you exported to your Music folder are kept either way.',
                            mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES then
        DelTree(ExpandConstant('{localappdata}\StemLab'), True, True, True);
end;
