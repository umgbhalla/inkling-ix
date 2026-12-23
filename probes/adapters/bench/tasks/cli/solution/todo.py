import argparse, json, os, sys
FILE = os.environ.get("TODO_FILE", "todo.json")
def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("add"); q.add_argument("text"); q.add_argument("--tag", action="append", default=[])
    q = sub.add_parser("list"); q.add_argument("--json", action="store_true"); q.add_argument("--tag")
    for c in ("done", "rm"): sub.add_parser(c).add_argument("id", type=int)
    sub.add_parser("undo")
    a = p.parse_args()
    d = json.load(open(FILE)) if os.path.exists(FILE) else []
    if isinstance(d, list): d = {"items": d, "next": max([i["id"] for i in d], default=0) + 1, "past": []}
    for i in d["items"]: i.setdefault("tags", [])
    it = d["items"]
    if a.cmd == "list":
        show = [i for i in it if a.tag is None or a.tag in i["tags"]]
        if a.json: print(json.dumps([{k: i[k] for k in ("id", "text", "done", "tags")} for i in show]))
        else:
            for i in show: print(f"{i['id']} [{'x' if i['done'] else ' '}] {i['text']}" + "".join(" #" + t for t in i["tags"]))
        return
    old = json.loads(json.dumps(it))
    if a.cmd == "undo":
        if not d["past"]: sys.exit("nothing to undo")
        d["items"] = d["past"].pop()
    else:
        if a.cmd == "add":
            it.append({"id": d["next"], "text": a.text, "done": False, "tags": a.tag}); d["next"] += 1
        else:
            f = [i for i in it if i["id"] == a.id]
            if not f: sys.exit(f"no item {a.id}")
            if a.cmd == "done": f[0]["done"] = True
            else: it.remove(f[0])
        d["past"].append(old)
    json.dump(d, open(FILE, "w"))
if __name__ == "__main__": main()
