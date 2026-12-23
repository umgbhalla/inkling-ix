"""check.py CHECKS PROJECT: runs each hidden check on the project, prints passed and all."""
import sys,os,io,contextlib,signal
HERE=os.path.abspath(sys.argv[2]); sys.path.insert(0,HERE); os.chdir(HERE); src=open(sys.argv[1]).read(); real=sys.stdout; n=src.count('lambda:') ; res=[]
def ring(*_): raise TimeoutError
signal.signal(signal.SIGALRM,ring)
try:
    signal.alarm(20)
    with contextlib.redirect_stdout(io.StringIO()): space={'HERE':HERE,'__name__':'checks'}; exec(src,space)
    for one in space['C']:
        signal.alarm(20)
        try:
            with contextlib.redirect_stdout(io.StringIO()): res.append(bool(one()))
        except BaseException as e: res.append(False)
    signal.alarm(0); print(sum(res),len(res),*[i for i,r in enumerate(res) if not r],file=real)
except BaseException as e: print(0,-1,repr(e)[:200].replace('\n',' '),file=real)
