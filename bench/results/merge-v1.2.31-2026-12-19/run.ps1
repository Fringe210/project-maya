# One A/B run on the production DeepSeek-V4.1-Flash-1214 Maya-S config (maya-ds4.json): only the engine and the HIP DLL
# change. The run gets its own folder (config, logs, slots, copies of the pack's calibration files), starts the server,
# waits for it, runs the 9-request replay and stops the server again.
# pwsh run.ps1 <name> <engine.exe> <helper.dll> [KEY=VALUE ...]
param([string]$name, [string]$exe, [string]$dll, [Parameter(ValueFromRemainingArguments = $true)][string[]]$kv)
$ErrorActionPreference = 'Stop'
$R = 'E:\project-maya\bench\results\merge-v1.2.31-2026-12-19'
$prod = 'E:\project-maya\maya-ds4.json'
if (Get-Process maya-backend -ErrorAction SilentlyContinue) { throw 'a maya-backend is already running: stop it first' }

$cfg = Get-Content $prod -Raw | ConvertFrom-Json
$i = [array]::IndexOf($cfg.args, '--pack')
$pack = $cfg.args[$i + 1]
$run = "$R\$name"
New-Item -ItemType Directory -Force "$run\slots" | Out-Null
foreach ($f in 'lane-times.txt', 'vram-late.txt') { if (Test-Path "$pack\$f") { Copy-Item "$pack\$f" $run } }
$cfg.exe = $exe
$cfg.log = "$run\engine.log"
$cfg.env.DS4_HIP_HELPER_DLL = $dll
$cfg.env.MAYA_DS4_SLOT_DIR = "$run\slots"
$cfg.env | Add-Member -NotePropertyName DS4_LANE_CAL -NotePropertyValue "$run\lane-times.txt" -Force
$cfg.env | Add-Member -NotePropertyName MAYA_DS4_LATE_FILE -NotePropertyValue "$run\vram-late.txt" -Force
foreach ($pair in $kv) {
    $k, $v = $pair -split '=', 2
    $cfg.env | Add-Member -NotePropertyName $k -NotePropertyValue $v -Force
}
$cfg | ConvertTo-Json -Depth 10 | Set-Content "$run\maya-ds4-test.json" -Encoding utf8
(Get-FileHash $exe).Hash.Substring(0, 16) + "  $exe" | Set-Content "$run\binaries.txt"
(Get-FileHash $dll).Hash.Substring(0, 16) + "  $dll" | Add-Content "$run\binaries.txt"

$p = Start-Process -FilePath 'E:\project-maya\.venv\Scripts\python.exe' -ArgumentList @('serve/server.py', '--engine', 'maya', '--config', "$run\maya-ds4-test.json", '--port', '8080', '--host', '127.0.0.1') -WorkingDirectory 'E:\project-maya' -RedirectStandardOutput "$run\stdout.log" -RedirectStandardError "$run\stderr.log" -WindowStyle Hidden -PassThru
$p.Id | Set-Content "$run\server.pid"
$t0 = Get-Date
$ready = $false
while (((Get-Date) - $t0).TotalSeconds -lt 1200) {
    Start-Sleep -Seconds 5
    if (Select-String -Path "$run\stdout.log" -Pattern '^ready:' -Quiet -ErrorAction SilentlyContinue) { $ready = $true; break }
    if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { break }
}
"[$name] ready=$ready after $([int]((Get-Date) - $t0).TotalSeconds) s"
if (Test-Path "$run\engine.log") {
    Get-Content "$run\engine.log" | Select-String -Pattern 'ring mode|MiB of VRAM free|free VRAM|helper check passed|helper check FAILED|out of memory|error' | Select-Object -First 12 | ForEach-Object { $_.Line.Substring(0, [Math]::Min(200, $_.Line.Length)) }
}
try {
    if ($ready) { & 'E:\project-maya\.venv\Scripts\python.exe' -X utf8 "$R\replay.py" $run }
} finally {
    # the server and its engine
    $tree = @($p.Id) + @(Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $p.Id } | ForEach-Object { $_.ProcessId })
    foreach ($q in $tree) { Stop-Process -Id $q -Force -ErrorAction SilentlyContinue }
    $t1 = Get-Date
    while ((Get-Process maya-backend -ErrorAction SilentlyContinue) -and ((Get-Date) - $t1).TotalSeconds -lt 90) { Start-Sleep -Seconds 2 }
    "[$name] stopped"
}
