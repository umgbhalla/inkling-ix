"""Runs every task with both versions of the model through OpenCode. Goes on where it stopped. A file STOP ends it after the current run."""
import json,os,pathlib,shutil,subprocess,sys,time,re,urllib.request
B=pathlib.Path('/path/to/adapters/bench'); OC='/path/to/adapters/oc'; TASKS=['ledger','ttl','calc','cron','cli','patch']; LOG=B/'results.jsonl'; (B/'runs').mkdir(exist_ok=True)
done={(r['arm'],r['task'],r['round']) for r in map(json.loads,LOG.read_text().splitlines())} if LOG.exists() else set()
def gpu():
    m=re.search(r'"Device Utilization %"=(\d+)',subprocess.run(['ioreg','-r','-c','IOAccelerator','-d','1'],capture_output=True,text=True).stdout); return int(m[1])
def quiet():
    t=time.time()
    while time.time()-t<900:
        g=[]
        for _ in range(4): g.append(gpu()); time.sleep(1)
        if max(g)<15: break
        time.sleep(15)
    return max(g)
def up():
    try: return b'ok' in urllib.request.urlopen('http://127.0.0.1:8484/health',timeout=2).read()
    except OSError: return False
ARMS=sys.argv[1:] or ['plain','opencode']
for rnd in range(1,4):
    for arm in (ARMS if rnd%2 else ARMS[::-1]):
        todo=[t for t in TASKS if (arm,t,rnd) not in done]
        if not todo: continue
        assert not up(),'port in use'
        slog=B/f'server-{arm}-{rnd}.log'; server=subprocess.Popen(['bash',OC+'/serve.sh',arm],stderr=open(slog,'a'),start_new_session=True)
        try:
            for _ in range(120):
                if up(): break
                time.sleep(1)
            assert up(),'server did not start'
            for t in todo:
                if (B/'STOP').exists(): sys.exit('stopped')
                busy=quiet(); R=B/'runs'/f'{arm}-{t}-{rnd}'; shutil.rmtree(R,ignore_errors=True)
                for d in('home','tmp'): (R/d).mkdir(parents=True)
                P=R/'proj'; shutil.copytree(B/t/'start',P); shutil.copy(OC+'/opencode.json',P)
                g={**os.environ,'GIT_CONFIG_GLOBAL':'/dev/null'}
                subprocess.run('git init -q . && git add . && git -c user.name=t -c user.email=t@example.invalid commit -qm init',shell=True,cwd=P,env=g,check=True)
                env=dict(HOME=str(R/'home'),USER='tester',LOGNAME='tester',SHELL='/bin/bash',TERM='dumb',LANG='en_US.UTF-8',TMPDIR=str(R/'tmp'),PATH='/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin')
                at=slog.stat().st_size; t0=time.time(); late=False
                with open(R/'out.txt','w') as f:
                    p=subprocess.Popen(['sandbox-exec','-D',f'RUN={R}','-f',str(B/'sandbox.sb'),'/path/to/.opencode/bin/opencode','run','--standalone','--auto','--thinking',(B/t/'message.txt').read_text()],cwd=P,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    try: code=p.wait(900)
                    except subprocess.TimeoutExpired: late=True; code=None; os.killpg(p.pid,15); time.sleep(5)
                took=time.time()-t0
                W=pathlib.Path(subprocess.run(['mktemp','-d'],capture_output=True,text=True).stdout.strip()); shutil.copytree(P,W/'p',ignore=shutil.ignore_patterns('.git')); shutil.copy(B/'check.py',W); shutil.copy(B/t/'checks.py',W)
                c=subprocess.run(['sandbox-exec','-D',f'RUN={W}','-f',str(B/'sandbox.sb'),'/opt/homebrew/bin/python3' if os.path.exists('/opt/homebrew/bin/python3') else '/usr/bin/python3','-I',str(W/'check.py'),str(W/'checks.py'),str(W/'p')],capture_output=True,text=True,timeout=300,env={**env,'TMPDIR':str(W),'HOME':str(W)}); shutil.rmtree(W,ignore_errors=True)
                last=(c.stdout.strip().splitlines() or ['0 -1 '+c.stderr[-150:]])[-1].split(' ',2)
                with open(slog) as f: f.seek(at); L=f.read().splitlines()
                q=[json.loads(x) for x in L if x.startswith('{')]; q=[x for x in q if x['prompt']>1500]
                r=dict(arm=arm,task=t,round=rnd,passed=int(last[0]),checks=int(last[1]),failed=last[2] if len(last)>2 else '',exit=code,late=late,seconds=round(took,1),requests=len(q),calls=sum(len(x['calls']) for x in q),wrote=sum(x['wrote'] for x in q),thinking=sum(x['thinking'] for x in q),
                    first=[q[0]['prompt'],q[0]['read_s']] if q else None,rereads=sum(x['kept']==0 for x in q[1:]),longest=max([x['prompt']+x['wrote'] for x in q],default=0),write_s=round(sum(x['write_s'] for x in q),1),read_s=round(sum(x['read_s'] for x in q),1),broken=sum(x.startswith('broken') for x in L),ends=[x['end'] for x in q if x['end']!='stop'],gpu_before=busy)
                with open(LOG,'a') as f: f.write(json.dumps(r)+'\n')
                print(json.dumps(r),flush=True); time.sleep(20)
        finally:
            try: os.killpg(server.pid,15)
            except OSError: pass
            subprocess.run(['pkill','-f','build-(opencode|half)/ix chat|build-instruct/ix chat .* 65536']); time.sleep(5)
print('ALL DONE',flush=True)
