import argparse
import json
import os
import sys

FILE = os.environ.get("TODO_FILE", "todo.json")


def load():
    if not os.path.exists(FILE):
        return []
    with open(FILE) as f:
        return json.load(f)


def save(items):
    with open(FILE, "w") as f:
        json.dump(items, f)


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("add").add_argument("text")
    sub.add_parser("list")
    sub.add_parser("done").add_argument("id", type=int)
    sub.add_parser("rm").add_argument("id", type=int)
    a = p.parse_args(argv)
    items = load()
    if a.cmd == "add":
        items.append({"id": len(items) + 1, "text": a.text, "done": False})
        save(items)
    elif a.cmd == "list":
        for i in items:
            print(f"{i['id']} [{'x' if i['done'] else ' '}] {i['text']}")
    else:
        found = [i for i in items if i["id"] == a.id]
        if not found:
            sys.exit(f"no item {a.id}")
        if a.cmd == "done":
            found[0]["done"] = True
        else:
            items.remove(found[0])
        save(items)


if __name__ == "__main__":
    main()
