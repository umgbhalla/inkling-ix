import copy,random,json
from jsondiff import diff,apply,invert
def same(a,b):
    if isinstance(a,bool)!=isinstance(b,bool): return False
    if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list): return isinstance(b,list) and len(a)==len(b) and all(map(same,a,b))
    return a==b
def rnd(r,d=3):
    c=r.randrange(8 if d else 5)
    if c<5: return r.choice([0,1,True,False,None,'a','b',2.5,'',3])
    if c<7: return {r.choice('abcd'):rnd(r,d-1) for _ in range(r.randrange(4))}
    return [rnd(r,d-1) for _ in range(r.randrange(5))]
def many(kind):
    r=random.Random(5)
    for _ in range(1500):
        a,b=rnd(r),rnd(r)
        if r.random()<.5 and isinstance(a,(dict,list)):
            b=copy.deepcopy(a)
            if isinstance(b,list): b.insert(r.randrange(len(b)+1),rnd(r,1))
            else: b[r.choice('abcd')]=rnd(r,1)
        a0,b0=copy.deepcopy(a),copy.deepcopy(b); o=diff(a,b); x=apply(a,o)
        if kind==0 and not same(x,b): return False
        if kind==1 and not same(apply(x,invert(o)),a): return False
        if kind==2 and not(same(a,a0) and same(b,b0)): return False
    return True
def bad(a,o):
    try: apply(a,o)
    except ValueError: return True
def one(a,b): return len(diff(a,b))==1 and same(apply(a,diff(a,b)),b)
def share():
    a={}; b={'x':[1]}; x=apply(a,diff(a,b)); x['x'].append(2); return b=={'x':[1]}
C=[lambda:many(0),lambda:many(1),lambda:many(2),lambda:one([1,2,3],[1,3]),lambda:one([1,2,3],[0,1,2,3]),lambda:one([1,2,3],[1,2,9,3]),lambda:len(diff(1,True))==1 and diff(1,1.0)==[],
lambda:diff({'a':{'b':1}},{'a':{'b':2}})==[{'op':'replace','path':['a','b'],'old':1,'value':2}],lambda:bad({'a':1},[{'op':'remove','path':['a'],'old':2}]),lambda:bad({'a':1},[{'op':'add','path':['a'],'value':2}]),lambda:bad({},[{'op':'remove','path':['x'],'old':2}]),
lambda:bad([1],[{'op':'add','path':[5],'value':2}]),lambda:share(),lambda:diff({'a':[1]},{'a':[1]})==[]]