import subprocess,sys,json,os,tempfile
class S:
    def __init__(s,old=None):
        s.d=tempfile.mkdtemp(); s.f=os.path.join(s.d,'t.json')
        if old is not None: json.dump(old,open(s.f,'w'))
    def __call__(s,*a):
        r=subprocess.run([sys.executable,os.path.join(HERE,'todo.py'),*a],capture_output=True,text=True,env={**os.environ,'TODO_FILE':s.f},cwd=s.d); s.r=r; return r.stdout
    def js(s,*a): return json.loads(s('list','--json',*a))
def a():
    s=S(); s('add','x','--tag','p','--tag','q'); s('add','y'); return s.js()==[{'id':1,'text':'x','done':False,'tags':['p','q']},{'id':2,'text':'y','done':False,'tags':[]}]
def b():
    s=S(); s('add','x','--tag','p','--tag','q'); s('add','y'); return s('list')=='1 [ ] x #p #q\n2 [ ] y\n' and s('list','--tag','p')=='1 [ ] x #p #q\n' and [i['id'] for i in s.js('--tag','q')]==[1]
def c():
    s=S([{'id':1,'text':'o','done':True}]); return s.js()==[{'id':1,'text':'o','done':True,'tags':[]}] and s('list')=='1 [x] o\n'
def d():
    s=S(); s('add','x'); s('add','y'); s('rm','2'); s('add','z'); return [i['id'] for i in s.js()]==[1,3]
def e():
    s=S(); s('add','x'); s('done','1'); s('rm','1'); s('undo'); r=s('list')=='1 [x] x\n'; s('undo'); r=r and s('list')=='1 [ ] x\n'; s('undo'); return r and s('list')==''
def f():
    s=S(); s('undo'); return s.r.returncode==1 and 'nothing to undo' in s.r.stderr and s.r.stdout==''
def g():
    s=S(); s('add','x'); s('add','y'); s('add','z'); s('rm','2'); s('undo'); return [i['text'] for i in s.js()]==['x','y','z']
def h():
    s=S([{'id':4,'text':'o','done':False}]); s('add','n'); s('done','9'); return s.js()[1]['id']==5 and s.r.returncode==0
def i():
    s=S(); s('done','3'); return s.r.returncode!=0 and 'no item 3' in s.r.stderr
def j():
    s=S(); s('add','x'); s('undo'); s('undo'); return s.r.returncode==1
C=[a,b,c,d,e,f,g,h,i,j]