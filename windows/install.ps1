# Установка автомонтажа на Windows (один раз). Запускается из «Запустить монтаж.bat».
# Всё ставится внутрь папки проекта (tools\, .venv\), права администратора не нужны.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$root  = Split-Path -Parent $PSScriptRoot
$tools = Join-Path $root 'tools'
New-Item -ItemType Directory -Force -Path $tools | Out-Null
Set-Location $root

function Say($t) { Write-Host ''; Write-Host "-> $t" -ForegroundColor Yellow }

function Save-Url($u, $out) {
    # curl.exe есть в Windows 10 (1803+) и 11: показывает прогресс и сам бросает зависшую закачку
    # (меньше 30 КБ/с дольше минуты), чтобы перейти к следующему зеркалу, а не висеть вечно.
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --fail --progress-bar --ssl-no-revoke --connect-timeout 30 `
            --speed-limit 30000 --speed-time 60 --retry 1 -o $out $u
        if ($LASTEXITCODE -ne 0) { throw "загрузка прервалась (curl, код $LASTEXITCODE)" }
    } else {
        Invoke-WebRequest -Uri $u -OutFile $out -UseBasicParsing -TimeoutSec 900
    }
}

function Get-Zip($urls, $name) {
    $zip = Join-Path $tools "$name.zip"
    $dir = Join-Path $tools "$name-tmp"
    foreach ($u in $urls) {
        try {
            Write-Host "   $u"
            Save-Url $u $zip
            if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }
            New-Item -ItemType Directory -Force -Path $dir | Out-Null
            if (Get-Command tar.exe -ErrorAction SilentlyContinue) { tar.exe -xf $zip -C $dir }
            if (-not (Get-Command tar.exe -ErrorAction SilentlyContinue) -or $LASTEXITCODE -ne 0) {
                Expand-Archive -Path $zip -DestinationPath $dir -Force
            }
            Remove-Item $zip -Force
            return $dir
        } catch {
            Write-Host "   не вышло: $($_.Exception.Message)" -ForegroundColor DarkGray
        }
    }
    throw "Не скачалось: $name. Проверьте интернет (или VPN) и запустите ещё раз."
}

try {
    # 1. uv — ставит Python и библиотеки
    $uv = Join-Path $tools 'uv\uv.exe'
    if (-not (Test-Path $uv)) {
        Say 'Скачиваю uv (установщик Python)...'
        $d = Get-Zip @('https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip') 'uv'
        New-Item -ItemType Directory -Force -Path (Join-Path $tools 'uv') | Out-Null
        Get-ChildItem $d -Recurse -Filter 'uv*.exe' | Copy-Item -Destination (Join-Path $tools 'uv') -Force
        Remove-Item $d -Recurse -Force
        if (-not (Test-Path $uv)) { throw 'uv не установился' }
    }

    # 2. ffmpeg — монтаж видео
    $ffmpeg = Join-Path $tools 'ffmpeg\bin\ffmpeg.exe'
    if (-not (Test-Path $ffmpeg)) {
        Say 'Скачиваю ffmpeg (~100 МБ)...'
        $d = Get-Zip @('https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip',
                       'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip') 'ffmpeg'
        $exe = Get-ChildItem $d -Recurse -Filter 'ffmpeg.exe' | Select-Object -First 1
        if (-not $exe) { throw 'В архиве ffmpeg нет ffmpeg.exe' }
        $dst = Join-Path $tools 'ffmpeg'
        if (Test-Path $dst) { Remove-Item $dst -Recurse -Force }
        Move-Item $exe.Directory.Parent.FullName $dst
        Remove-Item $d -Recurse -Force
        if (-not (Test-Path $ffmpeg)) { throw 'ffmpeg не установился' }
    }

    # 3. Python 3.12 и библиотеки
    Say 'Ставлю Python и библиотеки (несколько минут)...'
    $py = Join-Path $root '.venv\Scripts\python.exe'
    if (-not (Test-Path $py)) {
        & $uv venv --python 3.12 (Join-Path $root '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Не создалось окружение Python' }
    }
    & $uv pip install --python $py -r (Join-Path $root 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Не установились библиотеки Python' }

    # 4. Модель распознавания речи (~1,6 ГБ) — заранее, чтобы первый ролик не ждал
    Say 'Скачиваю модель распознавания речи (~1,6 ГБ, один раз)...'
    $env:PYTHONUTF8 = '1'
    & $py -c "from faster_whisper import WhisperModel; WhisperModel('large-v3-turbo', device='cpu', compute_type='int8'); print('Модель готова')"
    if ($LASTEXITCODE -ne 0) {
        Write-Host '   Модель не скачалась сейчас — скачается при первом ролике.' -ForegroundColor DarkYellow
    }

    Set-Content -Path (Join-Path $root '.venv\installed.ok') -Value (Get-Date -Format s)
    Say 'Установка закончена.'
    exit 0
} catch {
    Write-Host ''
    Write-Host "Ошибка: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
