# Stops the test server (server.pid of the previous run), creates <name> with the ring-on config plus the given env
# overrides (KEY=VALUE ...), starts the server, waits for it and runs the 9-request replay.
# pwsh variant.ps1 <prev_run> <name> KEY=VALUE ...
param([string]$prev, [string]$name, [Parameter(ValueFromRemainingArguments = $true)][string[]]$kv)
$ErrorActionPreference = 'Stop'
$R = 'E:\project-maya\bench\results\ds4-ring-2026-12-15'
$pack = 'E:\Maya-data\models\DeepSeek-V4.1-Flash-1017-GGUF\Maya-S\maya-ds4'

# the previous server and its engine
$pidFile = "$R\$prev\server.pid"
if (Test-Path $pidFile) {
    $srv = [int](Get-Content $pidFile)
    $tree = @($srv)
    $kids = Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $srv }
    foreach ($k in $kids) { $tree += $k.ProcessId; $tree += (Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $k.ProcessId }).ProcessId }
    foreach ($p in ($tree | Where-Object { $_ })) { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue }
}
$t0 = Get-Date
while ((Get-Process maya-backend -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*build-fix*' }) -and ((Get-Date) - $t0).TotalSeconds -lt 60) { Start-Sleep -Seconds 2 }
if (Get-Process maya-backend -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*build-fix*' }) { throw 'the test engine did not stop' }

# the variant's folder: the ring-on config, its own logs, slots and calibration copies
$run = "$R\$name"
New-Item -ItemType Directory -Force "$run\slots" | Out-Null
Copy-Item "$pack\lane-times.txt", "$pack\vram-late.txt" $run
$cfg = Get-Content "$R\ring-on\maya-ds4-test.json" -Raw | ConvertFrom-Json
$cfg.log = "$run\engine.log"
$cfg.env.DS4_LANE_CAL = "$run\lane-times.txt"
$cfg.env.MAYA_DS4_SLOT_DIR = "$run\slots"
$cfg.env.MAYA_DS4_LATE_FILE = "$run\vram-late.txt"
foreach ($pair in $kv) {
    $k, $v = $pair -split '=', 2
    $cfg.env | Add-Member -NotePropertyName $k -NotePropertyValue $v -Force
}
$cfg | ConvertTo-Json -Depth 10 | Set-Content "$run\maya-ds4-test.json" -Encoding utf8

$p = Start-Process -FilePath 'E:\project-maya\.venv\Scripts\python.exe' -ArgumentList @('serve/server.py', '--engine', 'maya', '--config', "$run\maya-ds4-test.json", '--port', '8080', '--host', '127.0.0.1') -WorkingDirectory 'E:\project-maya' -RedirectStandardOutput "$run\stdout.log" -RedirectStandardError "$run\stderr.log" -WindowStyle Hidden -PassThru
$p.Id | Set-Content "$run\server.pid"
$t0 = Get-Date
while (((Get-Date) - $t0).TotalSeconds -lt 420) {
    Start-Sleep -Seconds 4
    if (Select-String -Path "$run\stdout.log" -Pattern '^ready:' -Quiet -ErrorAction SilentlyContinue) { break }
    if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { throw 'the server ended while starting' }
}
"[$name] ready after $([int]((Get-Date) - $t0).TotalSeconds) s; env: $($kv -join ' ')"
Get-Content "$run\engine.log" | Select-String -Pattern 'ring mode|MiB of VRAM free|free VRAM|helper check passed|helper check FAILED' | ForEach-Object { $_.Line.Substring(0, [Math]::Min(200, $_.Line.Length)) }
& 'E:\project-maya\.venv\Scripts\python.exe' -X utf8 "$R\replay.py" $run
