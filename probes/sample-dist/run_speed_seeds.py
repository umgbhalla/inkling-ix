#!/usr/bin/env python3
"""Real user speed on ff2830c: 14 Instruct prompts, RedHat, 128 tokens, T=0.7/1.0,
three seeds per prompt (same seeds both temperatures), no taskpolicy/nice, short groups, nominal heat."""
import hashlib, json, os, pathlib, random, re, shutil, subprocess, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[2]
IX = ROOT / 'probes/.bin/speed-cand/ix'
MODEL = os.environ['MODEL']  # Instruct .safetensors
DRAFTER = os.environ['IX_DRAFTER']
PROMPTS = 'he0 he1 he2 he3 mt121 mt122 mt123 mt124 mt125 mt126 mt127 mt128 mt129 mt130'.split()
TEMPS = [0.7, 1.0]
SEEDS = [12345, 12346, 12347]
OUT = ROOT / 'probes/results/sample-speed-noprio'
OUT.mkdir(parents=True, exist_ok=True)
CLEANROOT = ROOT / 'probes/results/clean'

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def tlabel(t): return 'T0.7' if t == 0.7 else 'T1.0'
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
def save(rs):
    rs.sort(key=lambda r: r['idx'])
    (OUT / 'runs.json').write_text(json.dumps(rs, indent=2) + '\n')

def main():
    d = IX.parent
    tables = {n: os.path.realpath(d / n) for n in ('head_table', 'packed', 'draft_head.bin')}
    info = dict(ix=str(IX), ix_sha256=sha(IX), metallib_sha256=sha(d / 'ix.metallib'), tables=tables,
                head_table_meta_sha256=sha(tables['head_table'] + '/meta.json'),
                packed_ready_sha256=sha(tables['packed'] + '/ready.json'),
                draft_head_sha256=sha(tables['draft_head.bin']),
                temps=TEMPS, seeds=SEEDS, prompts=PROMPTS)
    (OUT / 'build_info.json').write_text(json.dumps(info, indent=2) + '\n')
    print('BUILD', info['ix_sha256'], info['metallib_sha256'], tables['head_table'], flush=True)
    runs = [(p, t, s) for p in PROMPTS for t in TEMPS for s in SEEDS]
    random.Random(20261224).shuffle(runs)
    results = []
    only = set(int(x) for x in sys.argv[1:]) if len(sys.argv) > 1 else None
    if only is not None and (OUT / 'runs.json').exists():
        old = json.loads((OUT / 'runs.json').read_text())
        results = [r for r in old if r['idx'] not in only]
    for idx, (stem, temp, seed) in enumerate(runs):
        if only is not None and idx not in only: continue
        time.sleep(2)
        ok, text = budget()
        with open(OUT / 'preflight.log', 'a') as f:
            f.write(f'{time.time():.3f} idx={idx:03d} {stem} {tlabel(temp)} s={seed} ok={int(ok)}\n{text}\n')
        if not ok:
            print(f'ABORT preflight not nominal idx={idx} {stem} {tlabel(temp)} s={seed}\n{text}', flush=True); save(results); raise SystemExit(2)
        tag = f'METAL-speed2-{idx:03d}-{stem}-{tlabel(temp)}-s{seed}'
        cdir = CLEANROOT / tag
        if cdir.exists(): shutil.rmtree(cdir)
        cmd = [str(ROOT / 'probes/harness/ixprobe'), tag, '--repeat', '1', '--timeout', '60', '--max-wait', '300', '--lease', 'cpu,gpu,mem', '--',
               'bash', '-c', f"cd {ROOT} && IX_DRAFTER={DRAFTER} {IX} generate {MODEL} probes/instruct/inputs/{stem}.ids 128 --temp {temp:g} --seed {seed}"]
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        out = (cdir / 'run-1.out').read_text(errors='replace') if (cdir / 'run-1.out').exists() else ''
        meta = (cdir / 'run-1.meta').read_text(errors='replace') if (cdir / 'run-1.meta').exists() else ''
        clean = 'clean=1' in meta
        tim, toks = parse(out)
        rec = dict(idx=idx, tag=tag, prompt=stem, T=temp, seed=seed, rc=rc, clean=clean, preflight_ok=True,
                   token_count=len(toks), token_sha256=hashlib.sha256((' '.join(map(str,toks))).encode()).hexdigest() if toks else None,
                   meta=meta.strip())
        if tim: rec.update(tim)
        (OUT / f'{tag}.out').write_text(out); (OUT / f'{tag}.meta').write_text(meta); (OUT / f'{tag}.json').write_text(json.dumps(rec, indent=2)+'\n')
        results.append(rec); save(results)
        print(f"{stem:5s} {tlabel(temp):4s} s={seed} rc={rc} clean={int(clean)} " +
              (f"N={rec.get('decode_tokens')} tok/s={rec.get('tok_s')} ms_wall={rec.get('ms_wall')} ms_gpu={rec.get('ms_gpu')} enc_ms={rec.get('encoding_ms')}" if tim else 'NO_TIMING'), flush=True)
        if rc != 0 or not clean:
            print(f'ABORT unclean/nonzero {tag} rc={rc} clean={clean}', flush=True); raise SystemExit(3)
        if tim is None or rec.get('decode_tokens') != 127 or len(toks) != 128:
            print(f'ABORT bad timing/tokens {tag}', flush=True); raise SystemExit(5)
    # summary (only complete 84)
    if len(results) != 84:
        print(f'PARTIAL {len(results)}/84 runs'); return
    for T in TEMPS:
        rs = [r for r in results if r['T'] == T]
        tok = sum(r['decode_tokens'] for r in rs)
        wall = sum(r['decode_tokens']*r['ms_wall']/1000 for r in rs)
        gpu = sum(r['decode_tokens']*r['ms_gpu']/1000 for r in rs)
        encs = sorted(r['encoding_ms'] for r in rs)
        print(f'SUMMARY {tlabel(T)} runs={len(rs)} clean={sum(r["clean"] for r in rs)} tokens={tok} decode_wall_s={wall:.3f} gpu_s={gpu:.3f} tok/s={tok/wall:.2f} enc_ms_med={encs[len(encs)//2]:.2f}')
    print('PER-PROMPT mean tok/s over 3 seeds: prompt T0.7 T1.0 paired%')
    for p in PROMPTS:
        a = [r['tok_s'] for r in results if r['prompt']==p and r['T']==0.7]
        b = [r['tok_s'] for r in results if r['prompt']==p and r['T']==1.0]
        ma, mb = sum(a)/len(a), sum(b)/len(b)
        print(f'{p:5s} {ma:6.1f} {mb:6.1f} {100*(mb/ma-1):+6.1f}%')
if __name__ == '__main__': main()
