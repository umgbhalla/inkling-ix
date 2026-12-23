#!/usr/bin/env python3
"""Greedy speed A=main 08b67cf vs B=ff2830c, 14 prompts, RedHat, 128 tokens, BAAB/ABBA per prompt.
Fresh tags, clean-only verdict, build hashes/tables recorded, abort on unclean/nonzero/encoding>2ms."""
import hashlib, json, os, pathlib, re, shutil, subprocess, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[2]
A = ROOT / 'probes/.bin/speed-main/ix'
B = ROOT / 'probes/.bin/speed-cand/ix'
MODEL = os.environ['MODEL']  # Instruct .safetensors
DRAFTER = os.environ['IX_DRAFTER']
PROMPTS = 'he0 he1 he2 he3 mt121 mt122 mt123 mt124 mt125 mt126 mt127 mt128 mt129 mt130'.split()
OUT = ROOT / 'probes/results/speed-abba-main'
OUT.mkdir(parents=True, exist_ok=True)
CLEANROOT = ROOT / 'probes/results/clean'

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def build_info():
    info = {}
    for arm, binp in [('A', A), ('B', B)]:
        d = binp.parent
        tables = {name: os.path.realpath(d / name) for name in ('head_table', 'packed', 'draft_head.bin')}
        info[arm] = dict(
            ix=str(binp), ix_sha256=sha(binp),
            metallib=str(d / 'ix.metallib'), metallib_sha256=sha(d / 'ix.metallib'),
            tables=tables,
            head_table_meta_sha256=sha(tables['head_table'] + '/meta.json'),
            packed_ready_sha256=sha(tables['packed'] + '/ready.json'),
            draft_head_sha256=sha(tables['draft_head.bin']),
        )
    if info['A']['tables'] != info['B']['tables']:
        raise SystemExit('ABORT tables differ between A and B: ' + repr((info['A']['tables'], info['B']['tables'])))
    for k in ('head_table_meta_sha256', 'packed_ready_sha256', 'draft_head_sha256'):
        if info['A'][k] != info['B'][k]: raise SystemExit(f'ABORT {k} differs')
    (OUT / 'build_info.json').write_text(json.dumps(info, indent=2) + '\n')
    print('BUILD A', info['A']['ix_sha256'], info['A']['metallib_sha256'], info['A']['tables']['head_table'], flush=True)
    print('BUILD B', info['B']['ix_sha256'], info['B']['metallib_sha256'], info['B']['tables']['head_table'], flush=True)
    return info

def budget():
    r = subprocess.run(['bash', str(ROOT / 'scripts/budget.sh')], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout or '') + (r.stderr or '')

def parse(out):
    m = re.search(r'prompt (\d+) tokens in ([\d.]+) s \| decode (\d+) tokens: ([\d.]+) tok/s, ([\d.]+) ms wall, ([\d.]+) ms GPU per token', out)
    enc = re.search(r'encoding ([\d.]+) ms', out)
    toks = []
    for line in out.splitlines():
        w = line.split()
        if len(w) >= 100 and all(x.isdigit() for x in w): toks = [int(x) for x in w]
    if not m: return None, toks
    d = dict(prompt_tokens=int(m.group(1)), prompt_s=float(m.group(2)), decode_tokens=int(m.group(3)),
             tok_s=float(m.group(4)), ms_wall=float(m.group(5)), ms_gpu=float(m.group(6)))
    if enc: d['encoding_ms'] = float(enc.group(1))
    return d, toks

def save_runs(results):
    results.sort(key=lambda r: (r['idx'], r['arm'], r['rep']))
    (OUT / 'runs.json').write_text(json.dumps(results, indent=2) + '\n')

def main():
    info = build_info()
    only = set(int(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else None
    results = []
    if (OUT / 'runs.json').exists():
        old = json.loads((OUT / 'runs.json').read_text())
        results = [r for r in old if (only is not None and r['idx'] not in only)] if only is not None else []
    first_run = len(results) == 0
    for idx, stem in enumerate(PROMPTS):
        if only is not None and idx not in only: continue
        order = [('A',1),('B',1),('B',2),('A',2)] if idx % 2 == 0 else [('B',1),('A',1),('A',2),('B',2)]
        for arm, rep in order:
            time.sleep(2)
            ok, text = budget()
            with open(OUT / 'preflight.log', 'a') as f:
                f.write(f'{time.time():.3f} idx={idx:02d} {stem} {arm}{rep} ok={int(ok)}\n{text}\n')
            if not ok:
                print(f'ABORT preflight not nominal before {arm}{rep} {stem}\n{text}', flush=True)
                save_runs(results); raise SystemExit(2)
            tag = f'METAL-abba-main-{idx:02d}-{stem}-{arm}{rep}'
            d = CLEANROOT / tag
            if d.exists(): shutil.rmtree(d)
            binp = A if arm == 'A' else B
            extra = '' if arm == 'A' else ' --temp 0'
            cmd = [str(ROOT / 'probes/harness/ixprobe'), tag, '--repeat', '1', '--timeout', '60', '--max-wait', '300', '--lease', 'cpu,gpu,mem', '--',
                   'bash', '-c', f"cd {ROOT} && IX_DRAFTER={DRAFTER} {binp} generate {MODEL} probes/instruct/inputs/{stem}.ids 128{extra}"]
            rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            out = (d / 'run-1.out').read_text(errors='replace') if (d / 'run-1.out').exists() else ''
            meta = (d / 'run-1.meta').read_text(errors='replace') if (d / 'run-1.meta').exists() else ''
            clean = 'clean=1' in meta
            tim, toks = parse(out)
            rec = dict(idx=idx, tag=tag, arm=arm, rep=rep, prompt=stem, rc=rc, clean=clean, preflight_ok=True,
                       token_count=len(toks), token_sha256=hashlib.sha256((' '.join(map(str,toks))).encode()).hexdigest() if toks else None,
                       tokens=toks, meta=meta.strip())
            if tim: rec.update(tim)
            (OUT / f'{tag}.out').write_text(out); (OUT / f'{tag}.meta').write_text(meta); (OUT / f'{tag}.json').write_text(json.dumps(rec, indent=2)+'\n')
            results.append(rec); save_runs(results)
            print(f"{arm}{rep} {stem:5s} rc={rc} clean={int(clean)} " + (f"N={rec.get('decode_tokens')} tok/s={rec.get('tok_s')} ms_wall={rec.get('ms_wall')} ms_gpu={rec.get('ms_gpu')} enc_ms={rec.get('encoding_ms')}" if tim else 'NO_TIMING'), flush=True)
            if rc != 0 or not clean:
                print(f'ABORT unclean/nonzero {tag} rc={rc} clean={clean}', flush=True); raise SystemExit(3)
            if tim is None or rec.get('decode_tokens') != 127 or len(toks) != 128:
                print(f'ABORT bad timing/tokens {tag}', flush=True); raise SystemExit(5)
            if first_run:
                first_run = False
                if rec.get('encoding_ms') is None or rec['encoding_ms'] > 2.0:
                    print(f'ABORT first run encoding {rec.get("encoding_ms")} > 2 ms', flush=True); raise SystemExit(4)
    # verdict
    ok_verdict = True
    if len(results) != 56:
        print(f'NO VERDICT: {len(results)}/56 runs'); ok_verdict = False
    if any((not r['clean']) or r['rc'] != 0 or r.get('decode_tokens') != 127 or r.get('token_count') != 128 for r in results):
        print('NO VERDICT: not all 56 clean with 127 decode tokens / 128 stdout tokens'); ok_verdict = False
    same_tokens = True
    for stem in PROMPTS:
        rs = [r for r in results if r['prompt'] == stem]
        if len(rs) != 4 or len({r.get('token_sha256') for r in rs}) != 1:
            print('TOKEN MISMATCH/MISSING', stem, [(r['arm']+str(r['rep']), r.get('token_sha256')) for r in rs]); same_tokens = False
    print('same_tokens_all_prompts', same_tokens)
    a = [r for r in results if r['arm']=='A' and 'tok_s' in r]; b = [r for r in results if r['arm']=='B' and 'tok_s' in r]
    def agg(rs):
        tok = sum(r['decode_tokens'] for r in rs)
        wall = sum(r['decode_tokens']*r['ms_wall']/1000 for r in rs)
        gpu = sum(r['decode_tokens']*r['ms_gpu']/1000 for r in rs)
        prompt = sum(r['prompt_s'] for r in rs)
        return tok, wall, gpu, prompt
    ta, wa, ga, pa = agg(a); tb, wb, gb, pb = agg(b)
    print(f'ARM A runs={len(a)} tokens={ta} decode_wall_s={wa:.3f} gpu_s={ga:.3f} prompt_s={pa:.3f} tok/s={ta/wa:.2f}')
    print(f'ARM B runs={len(b)} tokens={tb} decode_wall_s={wb:.3f} gpu_s={gb:.3f} prompt_s={pb:.3f} tok/s={tb/wb:.2f}')
    enc = [r.get('encoding_ms') for r in results]
    print(f'encoding ms min/median/max {min(enc):.2f}/{sorted(enc)[len(enc)//2]:.2f}/{max(enc):.2f}')
    if ok_verdict and same_tokens and len(a)==28 and len(b)==28:
        print(f'B vs A decode wall {100*(wb/wa-1):+.2f}% ; GPU {100*(gb/ga-1):+.2f}% ; PASS<=+2%: {wb <= 1.02*wa}')
    else:
        print('VERDICT INVALID')

if __name__ == '__main__': main()
