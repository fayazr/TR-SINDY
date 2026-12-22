/*
 * Single-file self-extracting Windows x86_64 launcher stub.
 *
 * Binary layout:
 *   [PE32+ stub] [ZIP payload] [uint64_t offset] [uint64_t size] [16-byte magic "TRSFX_ZIP_V1\0\0\0\0"]
 *
 * On first launch: extracts the embedded ZIP payload once into
 * %LOCALAPPDATA%\<APP_DIR>\<APP_VERSION>\ using Windows' built-in tar.exe,
 * writes a .ready stamp, and launches <APP_EXE>.
 * On subsequent launches: starts <APP_EXE> immediately.
 */
#define UNICODE
#define _UNICODE
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shlobj.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef APP_DIR
#define APP_DIR L"DrishtiVision"
#endif
#ifndef APP_VERSION
#define APP_VERSION L"3.0.2"
#endif
#ifndef APP_EXE
#define APP_EXE L"DrishtiVision.exe"
#endif

static const char SFX_MAGIC[16] = "TRSFX_ZIP_V1\0\0\0";

static void show_error(const wchar_t *msg) {
    MessageBoxW(NULL, msg, APP_DIR, MB_OK | MB_ICONERROR);
}

static BOOL ensure_dir_recursive(const wchar_t *path) {
    wchar_t tmp[MAX_PATH];
    wcsncpy(tmp, path, MAX_PATH - 1);
    tmp[MAX_PATH - 1] = L'\0';
    for (wchar_t *p = tmp + 3; *p; ++p) {
        if (*p == L'\\' || *p == L'/') {
            wchar_t saved = *p;
            *p = L'\0';
            CreateDirectoryW(tmp, NULL);
            *p = saved;
        }
    }
    return CreateDirectoryW(tmp, NULL) || GetLastError() == ERROR_ALREADY_EXISTS;
}

static BOOL extract_payload(const wchar_t *self_path, const wchar_t *install_dir) {
    HANDLE hSelf = CreateFileW(self_path, GENERIC_READ, FILE_SHARE_READ, NULL,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hSelf == INVALID_HANDLE_VALUE) {
        show_error(L"Could not open launcher executable.");
        return FALSE;
    }

    LARGE_INTEGER fsize;
    if (!GetFileSizeEx(hSelf, &fsize) || fsize.QuadPart < 32) {
        CloseHandle(hSelf);
        show_error(L"Invalid single-file package (too small).");
        return FALSE;
    }

    LARGE_INTEGER seek;
    seek.QuadPart = fsize.QuadPart - 32;
    if (!SetFilePointerEx(hSelf, seek, NULL, FILE_BEGIN)) {
        CloseHandle(hSelf);
        return FALSE;
    }

    uint64_t payload_offset = 0, payload_size = 0;
    char magic[16] = {0};
    DWORD nread = 0;
    if (!ReadFile(hSelf, &payload_offset, 8, &nread, NULL) || nread != 8 ||
        !ReadFile(hSelf, &payload_size, 8, &nread, NULL) || nread != 8 ||
        !ReadFile(hSelf, magic, 16, &nread, NULL) || nread != 16 ||
        memcmp(magic, SFX_MAGIC, 16) != 0) {
        CloseHandle(hSelf);
        show_error(L"Embedded application payload not found.");
        return FALSE;
    }

    wchar_t temp_dir[MAX_PATH];
    wchar_t temp_zip[MAX_PATH];
    if (!GetTempPathW(MAX_PATH, temp_dir)) {
        CloseHandle(hSelf);
        return FALSE;
    }
    _snwprintf(temp_zip, MAX_PATH, L"%ls%ls-%ls.zip", temp_dir, APP_DIR, APP_VERSION);

    HANDLE hZip = CreateFileW(temp_zip, GENERIC_WRITE, 0, NULL,
                              CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY, NULL);
    if (hZip == INVALID_HANDLE_VALUE) {
        CloseHandle(hSelf);
        show_error(L"Could not create temporary extraction file.");
        return FALSE;
    }

    seek.QuadPart = (LONGLONG)payload_offset;
    SetFilePointerEx(hSelf, seek, NULL, FILE_BEGIN);

    BYTE *buf = (BYTE *)HeapAlloc(GetProcessHeap(), 0, 1024 * 1024);
    uint64_t remaining = payload_size;
    BOOL ok = (buf != NULL);
    while (ok && remaining > 0) {
        DWORD chunk = (remaining > 1024 * 1024) ? (1024 * 1024) : (DWORD)remaining;
        DWORD got = 0, wrote = 0;
        if (!ReadFile(hSelf, buf, chunk, &got, NULL) || got == 0 ||
            !WriteFile(hZip, buf, got, &wrote, NULL) || wrote != got) {
            ok = FALSE;
            break;
        }
        remaining -= got;
    }
    if (buf) HeapFree(GetProcessHeap(), 0, buf);
    CloseHandle(hZip);
    CloseHandle(hSelf);

    if (!ok) {
        DeleteFileW(temp_zip);
        show_error(L"Failed while unpacking application archive.");
        return FALSE;
    }

    ensure_dir_recursive(install_dir);

    wchar_t cmd[MAX_PATH * 3];
    _snwprintf(cmd, MAX_PATH * 3, L"tar.exe -xf \"%ls\" -C \"%ls\"", temp_zip, install_dir);

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;

    if (!CreateProcessW(NULL, cmd, NULL, NULL, FALSE, CREATE_NO_WINDOW,
                        NULL, install_dir, &si, &pi)) {
        DeleteFileW(temp_zip);
        show_error(L"Could not run tar.exe to unpack application (Windows 10/11 required).");
        return FALSE;
    }

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    DeleteFileW(temp_zip);

    if (exit_code != 0) {
        show_error(L"Extraction failed. Please ensure sufficient disk space in AppData\\Local.");
        return FALSE;
    }
    return TRUE;
}

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE hPrev, LPWSTR lpCmdLine, int nShow) {
    (void)hInst; (void)hPrev; (void)nShow;

    wchar_t self_path[MAX_PATH];
    if (!GetModuleFileNameW(NULL, self_path, MAX_PATH)) {
        return 1;
    }

    wchar_t local_appdata[MAX_PATH];
    if (FAILED(SHGetFolderPathW(NULL, CSIDL_LOCAL_APPDATA, NULL, 0, local_appdata))) {
        show_error(L"Could not locate LocalAppData directory.");
        return 1;
    }

    wchar_t install_dir[MAX_PATH];
    wchar_t ready_file[MAX_PATH];
    wchar_t app_exe[MAX_PATH];
    _snwprintf(install_dir, MAX_PATH, L"%ls\\%ls\\%ls", local_appdata, APP_DIR, APP_VERSION);
    _snwprintf(ready_file, MAX_PATH, L"%ls\\.ready", install_dir);
    _snwprintf(app_exe, MAX_PATH, L"%ls\\%ls", install_dir, APP_EXE);

    if (GetFileAttributesW(ready_file) == INVALID_FILE_ATTRIBUTES ||
        GetFileAttributesW(app_exe) == INVALID_FILE_ATTRIBUTES) {
        if (!extract_payload(self_path, install_dir)) {
            return 1;
        }
        HANDLE hStamp = CreateFileW(ready_file, GENERIC_WRITE, 0, NULL,
                                    CREATE_ALWAYS, FILE_ATTRIBUTE_HIDDEN, NULL);
        if (hStamp != INVALID_HANDLE_VALUE) CloseHandle(hStamp);
    }

    wchar_t launch_cmd[MAX_PATH * 4];
    if (lpCmdLine && lpCmdLine[0] != L'\0') {
        _snwprintf(launch_cmd, MAX_PATH * 4, L"\"%ls\" %ls", app_exe, lpCmdLine);
    } else {
        _snwprintf(launch_cmd, MAX_PATH * 4, L"\"%ls\"", app_exe);
    }

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);

    if (!CreateProcessW(app_exe, launch_cmd, NULL, NULL, FALSE, 0,
                        NULL, install_dir, &si, &pi)) {
        show_error(L"Failed to launch application.");
        return 1;
    }

    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return 0;
}
