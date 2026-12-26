"""Mistral 5 Nano Maya-L with --parallel N on this PC: start the engine from a copy of maya-nemochonk-maya-l.json (the
production profile is not touched), keep the load's KV / VRAM lines, then one request alone and N at once.

python nc_par.py <name> <parallel> <context> [engine arg ...]      (e.g. nc_par.py p8-1m 8 1048576 --kv auto)
Output in .\\<name>\\: the config, engine.log, stdout/stderr, results.json, summary.json.
"""
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(r'E:\project-maya')
HERE = Path(__file__).resolve().parent
PROD = ROOT / 'maya-nemochonk-maya-l.json'
PY = ROOT / '.venv' / 'Scripts' / 'python.exe'
BASE = 'http://127.0.0.1:8080'
PROMPTS = [
    'Scrivi una funzione Python che restituisce i numeri primi fino a N con il crivello di Eratostene, con un breve commento.',
    'Spiega in tre frasi cosa fa una cache LRU e scrivi la sua classe in Python.',
    'Scrivi in C una funzione che inverte una lista concatenata singola, con un esempio di uso.',
    'Implementa in Python una ricerca binaria iterativa e una ricorsiva, e confrontale in due righe.',
    'Scrivi una classe Rust per una coda circolare di dimensione fissa con push e pop.',
    'Scrivi una query SQL che trova i cinque clienti con la spesa totale più alta nel 2025, con le tabelle ipotizzate.',
    'Scrivi in JavaScript una funzione debounce e spiega quando usarla rispetto a throttle.',
    'Implementa in Python il merge sort e indica la sua complessità nel caso peggiore.',
]
KEEP = re.compile(r'KV_ALLOC|kv|KV|VRAM|vram|slot|parallel|context|stream|resident|GiB|MiB|READY|error|Error|refus', re.I)


def api(path, body=None, timeout=1800):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def ask(i, max_tokens, out):
    body = {'messages': [{'role': 'user', 'content': PROMPTS[i % len(PROMPTS)]}], 'max_tokens': max_tokens,
            'reasoning_effort': 'low'}
    t = time.time()
    try:
        r = api('/v1/chat/completions', body)
        tm = r.get('timings') or {}
        out[i] = {'i': i, 'wall_s': round(time.time() - t, 3), 'prompt_n': tm.get('prompt_n'),
                  'n': tm.get('predicted_n') or (r.get('usage') or {}).get('completion_tokens'),
                  'tps': tm.get('predicted_per_second'), 'pps': tm.get('prompt_per_second'),
                  'drafts': f"{tm.get('draft_n_accepted')}/{tm.get('draft_n')}",
                  'text': ((r.get('choices') or [{}])[0].get('message') or {}).get('content', '')[:160]}
    except Exception as e:   # (an over-capacity or failed request is a result too)
        out[i] = {'i': i, 'wall_s': round(time.time() - t, 3), 'error': repr(e)[:300]}


def batch(n, max_tokens):
    out = [None] * n
    th = [threading.Thread(target=ask, args=(i, max_tokens, out)) for i in range(n)]
    t = time.time()
    for x in th:
        x.start()
        time.sleep(0.05)
    for x in th:
        x.join()
    wall = time.time() - t
    toks = sum(r.get('n') or 0 for r in out if 'error' not in r)
    return {'n': n, 'wall_s': round(wall, 2), 'tokens': toks, 'aggregate_tps': round(toks / wall, 1) if wall else None,
            'each_tps': [r.get('tps') for r in out], 'errors': [r['error'] for r in out if 'error' in r], 'rows': out}


def main():
    name, par, ctx = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    extra = sys.argv[4:]
    run = HERE / name
    run.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(PROD.read_text(encoding='utf-8'))
    args = cfg['args']

    def set_arg(flag, val):
        if flag in args:
            args[args.index(flag) + 1] = val
        else:
            args.extend([flag, val])
    set_arg('--max-context', str(ctx))
    set_arg('--parallel', str(par))
    i = 0
    while i < len(extra):   # (extra flags replace the profile's value, or are added)
        f = extra[i]
        if i + 1 < len(extra) and not extra[i + 1].startswith('--'):
            set_arg(f, extra[i + 1])
            i += 2
        else:
            if f not in args:
                args.append(f)
            i += 1
    if any(a in extra for a in ('--k', '--v')) and '--kv' in args and '--kv' not in extra:
        j = args.index('--kv')
        del args[j:j + 2]
    cfg['log'] = str(run / 'engine.log')
    (run / 'config.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8')
    so, se = open(run / 'stdout.log', 'wb'), open(run / 'stderr.log', 'wb')
    p = subprocess.Popen([str(PY), 'maya.py', '--config', str(run / 'config.json'), '--port', '8080', '--plain'],
                         cwd=str(ROOT), stdout=so, stderr=se, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    res = {'name': name, 'parallel': par, 'context': ctx, 'extra': extra}
    t0 = time.time()
    try:
        ready = False
        while time.time() - t0 < 1500 and p.poll() is None:
            time.sleep(5)
            try:
                api('/health', timeout=3)
                ready = True
                break
            except Exception:
                pass
        res['ready'] = ready
        res['load_s'] = round(time.time() - t0)
        print(f'[{name}] ready={ready} after {res["load_s"]} s', flush=True)
        if ready:
            try:
                res['props'] = api('/props', timeout=10)
            except Exception as e:
                res['props'] = repr(e)
            res['solo'] = batch(1, 400)
            print(f"[{name}] solo: {res['solo']['aggregate_tps']} t/s {res['solo']['errors']}", flush=True)
            res['batch'] = batch(par, 400)
            b = res['batch']
            print(f"[{name}] {par} at once: {b['tokens']} tokens in {b['wall_s']} s = {b['aggregate_tps']} t/s total; "
                  f"each {b['each_tps']} errors {len(b['errors'])}", flush=True)
            try:
                res['metrics'] = api('/metrics', timeout=10)
            except Exception:
                pass
    finally:
        subprocess.run(['taskkill', '/T', '/F', '/PID', str(p.pid)], capture_output=True)
        for _ in range(45):
            if b'maya-nemochonk' not in subprocess.run(['tasklist'], capture_output=True).stdout:
                break
            time.sleep(2)
        so.close()
        se.close()
        lines = []
        for f in (run / 'engine.log', run / 'stdout.log'):
            if f.exists():
                lines += [ln for ln in f.read_text(encoding='utf-8', errors='replace').splitlines() if KEEP.search(ln)]
        res['load_lines'] = lines[:200]
        (run / 'summary.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
        print(f'[{name}] stopped', flush=True)


if __name__ == '__main__':
    main()
