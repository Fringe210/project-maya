"""Replays the 9 requests of the 9 November fixture (observations.json: the same bodies, the same order) against the
server on 127.0.0.1:8080 (DeepSeek-V4.1-Flash-1214 Maya-S: the 14 December baseline is the 1017 model, shown only for
reference; the A/B here is pre-1242 (v1.2.31) against v1.2.42, same model and config).

python replay.py <run_dir> [label,label,...]
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

BASE = 'http://127.0.0.1:8080'
FIX = Path(r'E:\project-maya\bench\results\ds4-v1157-quick-2026-11-09-152117\observations.json')
BASELINE = Path(r'E:\project-maya\bench\results\merge-v1.2.16-2026-12-14\confronto-9-novembre\v1216-dopo-wsl\results.json')
CODES = ['AMBRA-4729', 'CEDRO-8361', 'OPALE-2957']


def api(path, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def summary(rows):
    code = [r for r in rows if r['label'].startswith('code-')]
    toks = sum(r['timings']['predicted_n'] for r in code)
    ms = sum(r['timings']['predicted_ms'] for r in code)
    out = {'decode_tps_code': round(toks / (ms / 1000.0), 2) if ms else None,
           'runs': [r['timings']['predicted_per_second'] for r in code]}
    for r in rows:
        if r['label'] == 'document-cold':
            out['prefill_tps'] = r['timings'].get('prompt_per_second')
            out['prefill_ms'] = r['timings'].get('prompt_ms')
        if r['label'] == 'document-return':
            out['return_s'] = round(r['wall_s'], 3)
            out['reused'] = r['timings'].get('cache_n')
    # verify windows: ms a round (the code rows)
    out['ms_round'] = [round(r['tiers'].get('verify_ms', 0) / max(1, r['tiers'].get('draft_rounds', 1)), 1) for r in code]
    out['helper_ms'] = [r['tiers'].get('helper_ms') for r in code]
    out['acceptance'] = round(100.0 * sum(r['timings'].get('draft_n_accepted', 0) for r in code) /
                              max(1, sum(r['timings'].get('draft_n', 0) for r in code)), 1)
    return out


def main():
    D = Path(sys.argv[1])
    D.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[2].split(',')) if len(sys.argv) > 2 else None
    fix = json.loads(FIX.read_text(encoding='utf-8'))
    m = api('/metrics')
    (D / 'engine-before.json').write_text(json.dumps(m.get('engine', {}), indent=2), encoding='utf-8')
    rows = []
    for f in fix:
        if only and f['label'] not in only:
            continue
        st = api('/status')
        assert not st.get('busy') and st.get('queued', 0) == 0, 'another request is running'
        body = f['request']
        t = time.perf_counter()
        out = api('/v1/chat/completions', body)
        wall = time.perf_counter() - t
        after = api('/metrics')
        tiers = after.get('tiers', {}).get('now', {})
        text = out['choices'][0]['message'].get('content', '') or ''
        row = {'label': f['label'], 'wall_s': round(wall, 4), 'usage': out.get('usage'), 'text': text,
               'timings': out.get('timings'), 'tiers': tiers}
        rows.append(row)
        tm = out.get('timings', {})
        print(json.dumps({'label': f['label'], 'wall_s': round(wall, 3), 'prompt_n': tm.get('prompt_n'),
                          'pps': tm.get('prompt_per_second'), 'n': tm.get('predicted_n'),
                          'tps': tm.get('predicted_per_second'), 'acc': f"{tm.get('draft_n_accepted')}/{tm.get('draft_n')}",
                          'helper': tiers.get('helper'), 'helper_ms': tiers.get('helper_ms'),
                          'helper_fb': tiers.get('helper_fb'), 'helper_dead': tiers.get('helper_dead'),
                          'verify_ms': tiers.get('verify_ms'), 'rounds': tiers.get('draft_rounds')}), flush=True)
        (D / 'results.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    problems = []
    for r in rows:
        if r['tiers'].get('helper_dead'):
            problems.append(r['label'] + ': helper dead')
        if r['tiers'].get('helper_fb'):
            problems.append(r['label'] + ': helper fallback %s' % r['tiers'].get('helper_fb'))
        if r['label'].startswith('document') and not all(c in r['text'] for c in CODES):
            problems.append(r['label'] + ': codes missing: ' + r['text'][:200])
    s = summary(rows)
    res = {'now': s, 'problems': problems}
    if BASELINE.exists() and not only:
        res['baseline_v1216_dopo_wsl'] = summary(json.loads(BASELINE.read_text(encoding='utf-8-sig')))
    (D / 'summary.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps(res, indent=1), flush=True)
    print('PROBLEMS' if problems else 'ALL CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()
