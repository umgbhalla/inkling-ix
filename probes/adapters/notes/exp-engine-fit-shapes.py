import json,struct,sys,collections
root='/path/to/adapters/hf/'
def hdr(p):
    with open(p,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; return json.loads(f.read(n))
for a in ['pi','opencode','hermes','codex','omp','dsh']:
    h=hdr(root+a+'/adapter_model.safetensors'); m=h.pop('__metadata__',None)
    c=collections.Counter(); par=0
    for k,v in h.items():
        import re
        c[(re.sub(r'\.\d+\.','.N.',k),tuple(v['shape']),v['dtype'])]+=1
        par+=v['shape'][0]*v['shape'][1]
    print(a,m,len(h),'params',par)
    if a=='opencode':
        for k,n in c.items(): print(k,n)
        print(sorted(h)[:4])
h=hdr('/path/to/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors')
for k,v in h.items():
    if k!='__metadata__' and ('layers.6.' in k and 'expert' not in k): print(k,v['shape'],v['dtype'])
