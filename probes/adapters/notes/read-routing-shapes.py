import json,struct,sys,collections
for n in sys.argv[2:]:
    p=f"{sys.argv[1]}/{n}/adapter_model.safetensors"
    with open(p,"rb") as f:
        h=json.loads(f.read(struct.unpack("<Q",f.read(8))[0]))
    h.pop("__metadata__",None)
    par=0;by=0;s=collections.Counter()
    for k,v in h.items():
        a,b=v["shape"];par+=a*b;by+=v["data_offsets"][1]-v["data_offsets"][0]
        s[(k.split(".layers.")[-1].split(".",1)[1],tuple(v["shape"]),v["dtype"])]+=1
    print(n,len(h),par,by)
    if n=="opencode":
        for x in sorted(s.items()):print(x)
