# Mistral 5 Nano Maya-L (maya-nemochonk-maya-l.json) on this PC: start through maya.py as AVVIA-MISTRAL-NANO.bat does,
# two short chat requests (cold and warm), then stop. Output in .\mistral-smoke\.
$ErrorActionPreference = 'Stop'
$Dir = 'E:\project-maya\bench\results\merge-v1.2.31-2026-12-19\mistral-smoke'
New-Item -ItemType Directory -Force $Dir | Out-Null
if (Get-Process maya-backend, maya-nemochonk -ErrorAction SilentlyContinue) { throw 'another Maya engine is running' }
$p = Start-Process -FilePath 'E:\project-maya\.venv\Scripts\python.exe' -ArgumentList @('maya.py', '--config', 'E:\project-maya\maya-nemochonk-maya-l.json', '--port', '8080', '--plain') -WorkingDirectory 'E:\project-maya' -RedirectStandardOutput "$Dir\stdout.log" -RedirectStandardError "$Dir\stderr.log" -WindowStyle Hidden -PassThru
$p.Id | Set-Content "$Dir\server.pid"
$t0 = Get-Date
$ready = $false
while (((Get-Date) - $t0).TotalSeconds -lt 1500) {
    Start-Sleep -Seconds 5
    try { $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8080/health' -TimeoutSec 3; if ($h) { $ready = $true; break } } catch {}
    if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { break }
}
"ready=$ready after $([int]((Get-Date) - $t0).TotalSeconds) s"
try {
    if ($ready) {
        $prompts = @(
            'Scrivi una funzione Python che restituisce i numeri primi fino a N con il crivello di Eratostene, con un breve commento.',
            'Spiega in tre frasi cosa fa una cache LRU e scrivi la sua classe in Python.'
        )
        $i = 0
        foreach ($q in $prompts) {
            $body = @{ messages = @(@{ role = 'user'; content = $q }); max_tokens = 600; reasoning_effort = 'low' } | ConvertTo-Json -Depth 5
            $t = Get-Date
            $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 900
            $wall = ((Get-Date) - $t).TotalSeconds
            $r | ConvertTo-Json -Depth 10 | Set-Content "$Dir\answer-$i.json" -Encoding utf8
            $tm = $r.timings
            "[$i] wall $([math]::Round($wall, 2)) s  prompt $($tm.prompt_n) tok @ $($tm.prompt_per_second) t/s  answer $($tm.predicted_n) tok @ $($tm.predicted_per_second) t/s  drafts $($tm.draft_n_accepted)/$($tm.draft_n)"
            $txt = [string]$r.choices[0].message.content
            '    ' + $txt.Substring(0, [Math]::Min(300, $txt.Length)).Replace("`n", ' | ')
            $i++
        }
        try { (Invoke-RestMethod -Uri 'http://127.0.0.1:8080/metrics' -TimeoutSec 10) | ConvertTo-Json -Depth 8 | Set-Content "$Dir\metrics.json" -Encoding utf8 } catch {}
    }
} finally {
    $tree = @($p.Id) + @(Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $p.Id } | ForEach-Object { $_.ProcessId })
    foreach ($k in @($tree)) { $tree += @(Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $k } | ForEach-Object { $_.ProcessId }) }
    foreach ($q in ($tree | Select-Object -Unique)) { Stop-Process -Id $q -Force -ErrorAction SilentlyContinue }
    $t1 = Get-Date
    while ((Get-Process maya-nemochonk -ErrorAction SilentlyContinue) -and ((Get-Date) - $t1).TotalSeconds -lt 90) { Start-Sleep -Seconds 2 }
    "stopped"
}
