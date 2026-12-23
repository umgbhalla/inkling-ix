from cache import Cache
class K:
    t=0
    def __call__(s): return s.t
def mk(n=2,ttl=10):
    k=K(); return Cache(n,ttl,clock=k),k
def a():
    c,k=mk(); c.put('a',1); return c.get('a')==1 and c.get('b',7)==7
def b():
    c,k=mk(); c.put('a',1); k.t=10; return c.get('a') is None and 'a' not in c and len(c)==0
def d():
    c,k=mk(); c.put('a',1); c.put('b',2); c.get('a'); c.put('c',3); return 'a' in c and 'b' not in c and c.stats()['evicted']==1
def e():
    c,k=mk(); c.put('a',1); c.put('b',2,ttl=1); c.get('b'); k.t=2; c.put('c',3); return 'a' in c and 'c' in c and c.stats()['evicted']==0
def f():
    c,k=mk(); c.put('a',1); c.put('b',2); 'a' in c; len(c); c.put('c',3); return 'a' not in c and 'b' in c
def g():
    c,k=mk(); c.put('a',1); c.put('b',2); c.put('a',5); c.put('c',3); return c.get('a')==5 and 'b' not in c and c.stats()['evicted']==1
def h():
    c,k=mk(); c.put('a',None); c.get('a'); c.get('z'); 'q' in c; s=c.stats(); return s['hits']==1 and s['misses']==1
def i():
    try: Cache(0,1)
    except ValueError: return True
def j():
    c,k=mk(); c.put('a',1,ttl=0); return c.get('a') is None
def l():
    c,k=mk(); c.put('a',1); k.t=9; c.put('a',2); k.t=15; return c.get('a')==2
C=[a,b,d,e,f,g,h,i,j,l]