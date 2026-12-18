@echo off
cd /d "%~dp0"
py -m pip install --user -q numpy imageio-ffmpeg certifi
py -m pip install --user -q yt-dlp
if not exist "%USERPROFILE%\AuroraBeat" mkdir "%USERPROFILE%\AuroraBeat"
(echo py& echo %~dp0.) > "%USERPROFILE%\AuroraBeat\engine_path.txt"
if exist "%APPDATA%\REAPER" (
  if not exist "%APPDATA%\REAPER\Scripts\AuroraBeat" mkdir "%APPDATA%\REAPER\Scripts\AuroraBeat"
  copy /y "%~dp0reaper\*.lua" "%APPDATA%\REAPER\Scripts\AuroraBeat\" >nul
)
py server.py
pause
