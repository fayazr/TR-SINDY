; ============================================================
;  Turbulence Realm — SINDy  Inno Setup Script
;  Produces a Windows installer (Setup.exe) with:
;    - Disclaimer / no-liability license page
;    - Install location selection
;    - Start Menu + optional Desktop shortcuts
;    - Add/Remove Programs entry with uninstaller
;    - Per-user data directory under %USERPROFILE%\.tr_sindy
; ============================================================

#define MyAppName        "Turbulence Realm SINDy"
#define MyAppVersion     "2.2.1"
#define MyAppPublisher   "Turbulence Realm"
#define MyAppURL         "https://www.turbulencerealm.com"
#define MyAppExeName     "TurbulenceRealmSINDy.exe"

[Setup]
; Basic metadata
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}

; Install location — Program Files on 64-bit Windows
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes

; Output
OutputBaseFilename=TurbulenceRealmSINDy-2.2.1-Setup
OutputDir=installer
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64

; Look & feel
SetupIconFile=logo.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
WizardStyle=modern
PrivilegesRequired=admin

; License / disclaimer page (shown before install)
LicenseFile=DISCLAIMER.txt
InfoBeforeFile=DISCLAIMER.txt

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop icon"; GroupDescription: "Additional icons:"; Flags: unchecked

[Files]
; Bundle the entire PyInstaller output folder
Source: "build\dist\TurbulenceRealmSINDy\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs
; Ensure logo.ico is installed for shortcut icons
Source: "logo.ico"; DestDir: "{app}"; Flags: ignoreversion

[Dirs]
; Per-user writable data directory for memmaps / session state.
; Created for every user at install time so the app never tries to
; write velocity memmaps into the read-only Program Files folder.
Name: "{%USERPROFILE}\.tr_sindy\velocity_mmaps"; Flags: uninsneveruninstall

[Icons]
; Start Menu shortcut — set StartIn to the user home so the app's
; per-user data directory is used, not Program Files.
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\logo.ico"; WorkingDir: "{%USERPROFILE}"
; Start Menu uninstall shortcut
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
; Optional desktop shortcut
Name: "{commondesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\logo.ico"; Tasks: desktopicon; WorkingDir: "{%USERPROFILE}"

[Run]
; Offer to launch the app after install
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent; WorkingDir: "{%USERPROFILE}"

[UninstallDelete]
; Clean up installed application files on uninstall.
; Per-user data under %USERPROFILE%\.tr-sindy is intentionally NOT
; removed so the user does not lose their work / session state.
Type: filesandordirs; Name: "{app}"
