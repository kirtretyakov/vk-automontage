@echo off
chcp 65001 >nul
title Автомонтаж
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PATH=%~dp0tools\ffmpeg\bin;%PATH%"

if not exist ".venv\installed.ok" goto install
if not exist "tools\ffmpeg\bin\ffmpeg.exe" goto install
goto run

:install
echo Первый запуск: ставлю всё нужное. Это 10-20 минут, нужен интернет.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\install.ps1"
if errorlevel 1 (
  echo.
  echo Установка не удалась. Сделайте скриншот этого окна и пришлите.
  pause
  exit /b 1
)

:run
rem Если панель уже запущена - перезапускаю, чтобы подхватить обновления
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"
echo.
echo Панель открывается в браузере: http://127.0.0.1:8765
echo Не закрывайте это окно, пока работаете. Закрыли окно - панель выключилась.
echo.
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 4; Start-Process 'http://127.0.0.1:8765'"
".venv\Scripts\python.exe" -m app.server
echo.
echo Панель остановилась.
pause
