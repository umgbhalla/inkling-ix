"""An OpenAI-compatible server on this Mac for one user, made for OpenCode: POST /v1/chat/completions, streamed, with tools and thinking.

usage: uv run --with tokenizers python cli/serve.py --model MODEL_DIR --build BUILD_DIR [--port 8484] [--room 65536]
Set IX_DRAFTER=DFLASH2.safetensors to turn on the neural drafter.

One engine, one kept chat: a request that goes on with the kept text reads only what is new, any other one starts from nothing.
The model's own ids are kept and used again when OpenCode sends an answer back, so the history stays the same token for token.
"""
import argparse
import json
import pathlib
import select
import socket
import sys
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "engine"))
from chat import END, MODEL, STOP, SYSTEM, TEXT, THINKING, USER, Engine, new_seed  # noqa: E402

SLICE = 256  # tokens per request to the engine. A client that has gone is noticed between two of them
EFFORTS = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}  # chat_template.jinja


def compact(x, **more):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), **more)


def content(message):
    """The text parts of a message."""
    c = message.get("content")
    if c is None or c == "":
        return []
    if isinstance(c, str):
        return [c]
    if any(not isinstance(p, str) and p.get("type", "text") not in ("text", "input_text") for p in c):
        raise ValueError("this server takes text only")
    return [p if isinstance(p, str) else p.get("text") or "" for p in c]


def arguments(call):
    """OpenAI sends the arguments as a string, the model's text holds an object."""
    a = call["function"].get("arguments") or "{}"
    try:
        a = json.loads(a) if isinstance(a, str) else a
    except ValueError:
        pass
    return a


class Text:
    """Messages to ids, as chat_template.jinja does it."""

    def __init__(self, tokenizer):
        self.tok = Tokenizer.from_file(str(tokenizer))
        self.tok.encode_special_tokens = True  # a file that spells out a control token stays plain text
        self.decode = self.tok.decode
        self.TOOL, self.XML, self.CALL = (self.tok.token_to_id(f"<|{n}|>") for n in ("message_tool", "content_xml", "content_invoke_tool_json"))
        self.written = OrderedDict()  # what the model wrote, by its meaning

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def block(self, who, kind, text, name=""):
        return [who, *(self.encode(name) if name else []), kind, *self.encode(text), END]

    @staticmethod
    def key(thinking, text, calls):
        return compact([thinking, text, [[n, a] for n, a in calls]], sort_keys=True)

    def remember(self, key, ids):
        self.written[key] = ids
        self.written.move_to_end(key)
        while len(self.written) > 5000:
            self.written.popitem(last=False)

    def assistant(self, m):
        thinking, text = m.get("reasoning_content") or "", content(m)
        calls = [(c["function"]["name"], arguments(c)) for c in m.get("tool_calls") or []]
        known = self.written.get(self.key(thinking, "".join(text), calls))
        if known:
            return known
        ids = self.block(MODEL, THINKING, thinking) if thinking else []
        for t in text or ([] if thinking or calls else [""]):
            ids += self.block(MODEL, TEXT, t)
        for name, a in calls:
            args = "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + compact(a[k]) for k in sorted(a)) + "}" if isinstance(a, dict) else compact(a)
            ids += self.block(MODEL, self.CALL, '{"name":' + compact(name) + ',"args":' + args + "}", name)
        return [*ids, STOP]

    def prompt(self, messages, tools, effort):
        ids, names, told = [], {}, False
        if tools:
            specs = [{"description": f.get("description") or "", "name": f["name"], "parameters": f.get("parameters") or {}, "type": "function"}
                     for f in (t.get("function", t) for t in tools)]
            ids += self.block(SYSTEM, self.XML, compact(specs, sort_keys=True), "tool_declare")
        line = self.block(SYSTEM, TEXT, f"Thinking effort level: {effort if effort else 0}")
        for m in messages:
            role = "system" if m["role"] == "developer" else m["role"]
            if role != "system" and not told:
                ids, told = ids + line, True
            if role == "assistant":
                names.update({c.get("id"): c["function"]["name"] for c in m.get("tool_calls") or []})
                ids += self.assistant(m)
            else:
                who, name = {"system": SYSTEM, "user": USER, "tool": self.TOOL}[role], ""
                if role == "tool":
                    name = m.get("name") or names.get(m.get("tool_call_id"), "")
                for t in content(m) or [""]:
                    ids += self.block(who, TEXT, t, name)
        return ids if told else ids + line


class Answer:
    """The model's ids to OpenAI pieces: thinking, text and tool calls."""

    def __init__(self, text, send):
        self.t, self.send, self.ids = text, send, []
        self.thinking, self.text, self.calls, self.thought = "", "", [], 0
        self.fresh()

    def fresh(self):
        self.kind, self.head, self.body, self.sent = None, [], [], 0

    def add(self, ids):
        for i in ids:
            self.ids.append(i)
            if i in (END, STOP):
                self.show(last=True)
                self.fresh()
            elif self.kind is None:
                if i in (TEXT, THINKING, self.t.CALL):
                    self.kind = i
                elif i != MODEL:
                    self.head.append(i)
            else:
                self.body.append(i)
                self.thought += self.kind == THINKING
        self.show()

    def show(self, last=False):
        if self.kind is None:
            return
        text = self.t.decode(self.body, skip_special_tokens=False)
        if self.kind == self.t.CALL:
            if last:
                self.call(text)
            return
        text = text if last else text.rstrip("\ufffd")
        new, self.sent = text[self.sent:], max(self.sent, len(text))
        if new and self.kind == THINKING:
            self.thinking += new
            self.send({"reasoning_content": new})
        elif new:
            self.text += new
            self.send({"content": new})

    def call(self, text):
        name = self.t.decode(self.head).strip()
        try:
            x = json.loads(text)
            name, args = x["name"], x["args"]
            shown = json.dumps(args, ensure_ascii=False)
        except (ValueError, KeyError, TypeError):  # the client tells the model that this call is broken
            args = shown = text
            print("broken tool call:", text[:300], file=sys.stderr, flush=True)
        self.send({"tool_calls": [{"index": len(self.calls), "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                   "function": {"name": name, "arguments": shown}}]})
        self.calls.append((name, args))


class Host:
    def __init__(self, a):
        self.a, self.text = a, Text(a.model / "tokenizer.json")
        self.turn, self.waiting = threading.Condition(), []
        self.busy, self.count = False, 0
        self.start()

    def start(self):
        flags = ["--temp", str(self.a.temp), "--seed", str(new_seed())] if self.a.temp else []
        self.engine = Engine([self.a.build / "ix", "chat", self.a.model / "model-00001-of-00001.safetensors", self.a.room, STOP, *flags])
        self.engine.open(self.a.room)
        self.fed, self.whole = [], True  # the ids the engine holds, and whether its last answer came to its end

    def goes_on(self, ids):
        return self.whole and len(ids) > len(self.fed) > 0 and ids[:len(self.fed)] == self.fed

    def enter(self, ids, tools):
        """One at a time. First what goes on with the kept chat, then small requests without tools (titles), then the rest."""
        with self.turn:
            self.count += 1
            me = (tools, self.count, ids)
            self.waiting.append(me)
            if tools and not self.goes_on(ids):
                self.turn.wait(0.3)  # the title of a new chat comes at the same moment: it goes first, or it would push the chat out
            while self.busy or min(self.waiting, key=lambda w: (not self.goes_on(w[2]), w[0], w[1])) is not me:
                self.turn.wait()
            self.waiting.remove(me)
            self.busy = True

    def leave(self):
        with self.turn:
            self.busy = False
            self.turn.notify_all()

    def answer(self, ids, most, send, gone):
        t0, first, out = time.time(), None, Answer(self.text, send)
        kept = len(self.fed) if self.goes_on(ids) else 0
        if not kept:
            self.engine.send("reset", *([new_seed()] if self.a.temp else []))
        self.fed = list(ids)

        def show(new):
            nonlocal first
            first = first or time.time()
            self.fed += new
            out.add(new)

        command = ["turn", min(SLICE, most), *ids[kept:]]
        while True:
            end = self.engine.send(*command, show=show)
            if end[0] == "error":
                self.fed, self.whole = [], True
                self.engine.send("reset")
                raise RuntimeError(" ".join(end[1:]))
            why = end[1]
            if why != "count" or len(out.ids) >= most or gone():
                break
            command = ["more", min(SLICE, most - len(out.ids))]
        self.whole = why == "stop"
        if self.whole:
            self.text.remember(self.text.key(out.thinking, out.text, out.calls), out.ids)
        now = time.time()
        first = first or now
        note = {"prompt": len(ids), "kept": kept, "read_s": round(first - t0, 2), "wrote": len(out.ids), "thinking": out.thought,
                "write_s": round(now - first, 2), "calls": [n for n, _ in out.calls], "end": why}
        print(json.dumps(note), file=sys.stderr, flush=True)
        reason = "tool_calls" if out.calls and self.whole else "stop" if self.whole else "length"
        return reason, {"prompt_tokens": len(ids), "completion_tokens": len(out.ids), "total_tokens": len(ids) + len(out.ids),
                        "prompt_tokens_details": {"cached_tokens": kept}, "completion_tokens_details": {"reasoning_tokens": out.thought}}


class Handler(BaseHTTPRequestHandler):
    host = None
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def wrong(self, text, code="invalid_request", status=400):
        self.reply(status, {"error": {"message": text, "type": "invalid_request_error", "code": code}})

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"status": "ok"})
        if self.path == "/v1/models":
            return self.reply(200, {"object": "list", "data": [{"id": self.host.a.name, "object": "model", "owned_by": "local"}]})
        self.wrong("not found", status=404)

    def gone(self):
        """The client has hung up."""
        try:
            return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        # A web page may post here without asking, but only as plain text, and it names its origin.
        if self.headers.get("origin") or not (self.headers.get("content-type") or "").startswith("application/json"):
            return self.wrong("only JSON from local programs", status=403)
        if self.path != "/v1/chat/completions":
            return self.wrong("not found", status=404)
        h = self.host
        try:
            q = json.loads(body)
            tools = q.get("tools") or []
            effort = q.get("reasoning_effort")
            effort = EFFORTS[effort] if isinstance(effort, str) else effort
            if effort is None:
                effort = h.a.effort if tools else h.a.small_effort
            with h.turn:
                ids = h.text.prompt(q["messages"], tools, effort)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            return self.wrong(f"{type(e).__name__}: {e}")
        if len(ids) + 256 > h.a.room:
            return self.wrong(f"This model's maximum context length is {h.a.room} tokens. Your messages have {len(ids)} tokens.", "context_length_exceeded")
        most = min(q.get("max_completion_tokens") or q.get("max_tokens") or h.a.most, h.a.room - len(ids))
        head, stream, whole = {"id": "chatcmpl-" + uuid.uuid4().hex[:24], "created": int(time.time()), "model": h.a.name}, q.get("stream"), {}
        lost = False

        def write(x):
            nonlocal lost
            try:
                self.wfile.write(b"data: " + (x if isinstance(x, bytes) else json.dumps(x, ensure_ascii=False).encode()) + b"\n\n")
                self.wfile.flush()
            except OSError:
                lost = True  # the engine still ends its piece, so that it stays in step

        def send(delta):
            if stream:
                return write({**head, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
            for k, v in delta.items():
                whole[k] = whole[k] + v if k in whole else v

        self.close_connection = True
        if stream:
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("cache-control", "no-cache")
            self.send_header("connection", "close")
            self.end_headers()
            send({"role": "assistant"})
        h.enter(ids, bool(tools))
        try:
            if lost or self.gone():
                return
            reason, usage = h.answer(ids, most, send, lambda: lost or self.gone())
        except RuntimeError as e:
            return write({"error": {"message": str(e)}}) if stream else self.wrong(str(e), status=500)
        except SystemExit as e:  # the engine died: the next request gets a new one
            print("engine:", e, file=sys.stderr, flush=True)
            h.start()
            return write({"error": {"message": "the engine stopped"}}) if stream else self.wrong("the engine stopped", status=500)
        finally:
            h.leave()
        if stream:
            write({**head, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
            write({**head, "object": "chat.completion.chunk", "choices": [], "usage": usage})
            write(b"[DONE]")
        else:
            message = {"role": "assistant", "content": None, **whole}
            self.reply(200, {**head, "object": "chat.completion", "choices": [{"index": 0, "message": message, "finish_reason": reason}], "usage": usage})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=pathlib.Path, required=True)
    p.add_argument("--build", type=pathlib.Path, required=True)
    p.add_argument("--name", default="inkling")
    p.add_argument("--port", type=int, default=8484)
    p.add_argument("--room", type=int, default=65536, help="most tokens in one chat")
    p.add_argument("--most", type=int, default=16384, help="most tokens in one answer when the client names no limit")
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--effort", type=float, default=0.9)
    p.add_argument("--small-effort", type=float, default=0.0, help="for requests without tools, such as chat titles")
    a = p.parse_args()
    Handler.host = Host(a)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    server.daemon_threads = True
    print(f"ready: http://127.0.0.1:{a.port}/v1", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        Handler.host.engine.close(now=True)
