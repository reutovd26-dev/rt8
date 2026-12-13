@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo === Сборка PC Guard 1.1 (mingw-w64) ===
windres pcguard.rc -O coff -o pcguard.res
if errorlevel 1 ( echo ОШИБКА windres & pause & exit /b 1 )
gcc pcguard.c pcguard.res -o PCGuard.exe -municode -mwindows -O2 -D__USE_MINGW_ANSI_STDIO=1 -lcomctl32 -lpsapi -liphlpapi -lws2_32 -lwinhttp -lpdh -lcomdlg32 -lshell32 -lole32
if errorlevel 1 ( echo ОШИБКА gcc & pause & exit /b 1 )
echo Готово: PCGuard.exe
pause
