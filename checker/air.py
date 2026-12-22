"""Run a compiled Metal kernel on symbols.

Addresses, sizes and loop counts are real numbers. Weights and activations are symbols. Each float operation makes a
term, and equal terms are the same object. So two kernels give the same bits if their outputs are the same terms,
as long as the GPU carries out the operations named in the IR (see README.md for what is trusted).

An IR function is translated to a Python generator. It yields wherever threads must meet: barriers and SIMD-group
operations. Dispatch.run plays all threads of one threadgroup, and stops on a race or on a read of unset memory.
"""
import itertools, random, re, struct, subprocess


# ---------------------------------------------------------------- terms

class Term:
    __slots__ = ("key", "n")
    def __init__(self, key): self.key, self.n = key, next(COUNT)
    def __repr__(self): return show(self)

TERMS, COUNT = {}, itertools.count()

def forget():
    """Free all terms but the constants, which translated kernels hold on to. Terms from before must not be used again."""
    keep = {k: t for k, t in TERMS.items() if k[0].startswith("const")}
    TERMS.clear(); TERMS.update(keep); DECIDED.clear(); UNSET.clear()

SWAP = {"fadd", "fmul", "fma", "fmuladd"}        # a + b = b + a and a * b = b * a, bit for bit, unless both are NaN

UNSET = []              # reads of unset memory in this run. What is computed from them is unset too.

def mk(*key):
    if UNSET and key[0] != "unset":
        for a in key:
            if type(a) is tuple and a: a = a[0]          # one bit of a term: (term, k)
            if type(a) is Term and a.key[0] == "unset": return a
    if key[0] in SWAP and key[1].n > key[2].n: key = (key[0], key[2], key[1]) + key[3:]
    t = TERMS.get(key)
    if t is None: t = TERMS[key] = Term(key)
    return t

def const(bits): return mk("const", bits)          # an f32 constant, by its bits
def fconst(x): return const(struct.unpack("<I", struct.pack("<f", x))[0])
ZERO = const(0)

def show(t, depth=4):
    if not isinstance(t, Term): return repr(t)
    if t.key[0] == "const": return repr(struct.unpack("<f", struct.pack("<I", t.key[1]))[0])
    if depth == 0: return "..."
    return t.key[0] + "(" + ", ".join(show(a, depth - 1) for a in t.key[1:]) + ")"


# ---------------------------------------------------------------- types

SIZES = {"i1": 1, "i8": 1, "i16": 2, "i32": 4, "i64": 8, "float": 4, "bfloat": 2, "half": 2, "double": 8}

class Reader:
    """A cursor over one line of IR."""
    def __init__(self, s, structs): self.s, self.i, self.structs = s, 0, structs
    def ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t": self.i += 1
    def peek(self, w): self.ws(); return self.s.startswith(w, self.i)
    def eat(self, w):
        if self.peek(w): self.i += len(w); return True
        return False
    def need(self, w):
        if not self.eat(w): raise SyntaxError(f"expected {w!r} at ...{self.s[self.i:self.i+60]!r} in {self.s!r}")
    def re(self, pat):
        self.ws(); m = re.compile(pat).match(self.s, self.i)
        if m: self.i = m.end()
        return m and m.group(0)

    def type(self):
        if self.eat("["):
            n = int(self.re(r"\d+")); self.need("x"); t = ("arr", n, self.type()); self.need("]")
        elif self.eat("<"):
            n = int(self.re(r"\d+")); self.need("x"); t = ("vec", n, self.type()); self.need(">")
        elif self.eat("{"):
            parts = []
            while not self.eat("}"): parts.append(self.type()); self.eat(",")
            t = ("struct", tuple(parts))
        elif self.peek("%"): t = ("name", self.re(r'%"[^"]*"|%[\w.]+'))
        else: t = self.re(r"i\d+|float|bfloat|half|double|void|label|metadata")
        if t is None: raise SyntaxError("type at " + self.s[self.i:self.i + 40])
        while True:
            self.re(r"addrspace\(\d+\)")
            if self.eat("*"): t = ("ptr", t)
            else: return t

    ATTRS = r"(noundef|nocapture|readonly|writeonly|readnone|nonnull|immarg|returned|align \d+|dereferenceable\(\d+\)|\"[^\"]*\")"
    def attrs(self):
        while self.re(self.ATTRS + r"(?=[\s,)])"): pass


def resolve(t, structs):
    while t[0] == "name": t = structs[t[1]]
    return t

def align(t, structs):
    t = resolve(t, structs)
    if isinstance(t, str): return SIZES[t]
    if t[0] == "vec": return size(t, structs)
    if t[0] == "arr": return align(t[2], structs)
    if t[0] == "struct": return max(align(p, structs) for p in t[1])
    return 8

def size(t, structs):
    """Bytes from one element of an array to the next."""
    t = resolve(t, structs)
    if isinstance(t, str): return SIZES[t]
    if t[0] == "vec": return (4 if t[1] == 3 else t[1]) * size(t[2], structs)
    if t[0] == "arr": return t[1] * size(t[2], structs)
    if t[0] == "struct":
        at = 0
        for p in t[1]: a = align(p, structs); at = -(-at // a) * a + size(p, structs)
        a = align(t, structs); return -(-at // a) * a
    return 8

def field(t, i, structs):
    at = 0
    for k, p in enumerate(t[1]):
        a = align(p, structs); at = -(-at // a) * a
        if k == i: return at, p
        at += size(p, structs)


# ---------------------------------------------------------------- operations on values
# A value is an int, a Term, a pointer (object, byte offset), a tuple (vector) or None (undef).

BITS = {"i1": 1, "i8": 8, "i16": 16, "i32": 32, "i64": 64}

def signed(a, bits): return a - (1 << bits) if a >> (bits - 1) & 1 else a

INT = {
    "add": lambda a, b, n: a + b, "sub": lambda a, b, n: a - b, "mul": lambda a, b, n: a * b,
    "and": lambda a, b, n: a & b, "or": lambda a, b, n: a | b, "xor": lambda a, b, n: a ^ b,
    "shl": lambda a, b, n: a << b, "lshr": lambda a, b, n: a >> b, "ashr": lambda a, b, n: signed(a, n) >> b,
    "udiv": lambda a, b, n: a // b, "urem": lambda a, b, n: a % b,
}
CMP = {"eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "lt": lambda a, b: a < b, "le": lambda a, b: a <= b,
       "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b}

def each(f, *vs):
    """Apply f to scalars, or to vectors element by element."""
    for v in vs:
        if type(v) is tuple and not is_ptr(v): return tuple(f(*e) for e in zip(*vs))
    return f(*vs)

def is_ptr(v): return type(v) is tuple and len(v) == 2 and isinstance(v[0], Memory)

# A symbolic integer is a Term. Its bits are pairs (term, k), lowest first. Moving bits around with masks and shifts
# gives a ("vec", bits...) term, so two ways to unpack the same bits end in the same term.

def width(t, n):
    k = t.key
    if k[0] == "in": return min(n, k[3] * 8)
    if k[0] == "vec": return min(n, len(k) - 1)
    if k[0] == "bits": return min(n, 32)
    m = re.search(r":(\d+)$", k[0])
    return min(n, int(m[1])) if m else n

def bits_of(v, n):
    if type(v) is int: return [v >> i & 1 for i in range(n)]
    w = width(v, n)
    b = list(v.key[1:1 + w]) if v.key[0] == "vec" else [(v, i) for i in range(w)]
    return b + [0] * (n - w)

def from_bits(b):
    while b and b[-1] == 0: b = b[:-1]
    if all(type(x) is int for x in b): return sum(x << i for i, x in enumerate(b))
    t = b[0][0] if type(b[0]) is tuple else None
    if t is not None and len(b) == width(t, 64) and all(x == (t, i) for i, x in enumerate(b)): return t
    return mk("vec", *b)

def bit_and(a, b): return 0 if a == 0 or b == 0 else b if a == 1 else a if b == 1 or a == b else None
def bit_or(a, b): return b if a == 0 else a if b == 0 or a == b else 1 if a == 1 or b == 1 else None

def int_op(op, n):
    f, mask = INT[op], (1 << n) - 1
    def g(a, b):
        if type(a) is int and type(b) is int: return f(a, b, n) & mask
        if a is None or b is None: return None
        if op == "shl" and type(b) is int: return from_bits(([0] * b + bits_of(a, n))[:n])
        if op == "lshr" and type(b) is int: return from_bits(bits_of(a, n)[b:])
        if op in ("and", "or"):
            out = [(bit_and if op == "and" else bit_or)(x, y) for x, y in zip(bits_of(a, n), bits_of(b, n))]
            if None not in out: return from_bits(out)
        if op in ("add", "or", "xor") and b == 0: return a
        return mk(f"{op}:{n}", a, b)
    return g

def rotate(n):
    """Rotate left, as Metal defines it."""
    def g(a, k):
        if type(k) is not int: return mk(f"rotate:{n}", a, k)
        b = bits_of(a, n); k %= n
        return from_bits(b[n - k:] + b[:n - k])
    return g

def int_fn(name, n, f):
    return lambda *a: f(*a) & ((1 << n) - 1) if all(type(x) is int for x in a) else mk(f"{name}:{n}", *a)

def icmp(pred, n):
    if pred in ("eq", "ne"): f = CMP[pred]
    elif pred[0] == "u": f = CMP[pred[1:]]
    else: h = CMP[pred[1:]]; f = lambda a, b: h(signed(a, n), signed(b, n))
    def g(a, b):
        if type(a) is int and type(b) is int: return int(f(a, b))
        return mk("icmp " + pred, a, b)
    return g

PATH = [None]           # a seed: which way branches on data go

def decide(c):
    """A branch on data has no known direction. With a seed set, each condition gets one, the same in every kernel."""
    if type(c) is int: return c
    if c.key[0] == "unset": raise Fault(f"{c.key[1]}: read before any write, and used in a branch")
    if PATH[0] is None: raise Fault("branch on data: " + show(c))
    if c not in DECIDED: DECIDED[c] = random.Random(f"{PATH[0]} {len(DECIDED)}").random() < 0.5
    return DECIDED[c]
DECIDED = {}

def number(t): return struct.unpack("<f", struct.pack("<I", t.key[1]))[0]

def fcmp(pred):
    f = CMP.get({"oeq": "eq", "une": "ne"}.get(pred, pred[1:]))
    def g(a, b):
        if a.key[0] == b.key[0] == "const" and f and number(a) == number(a) and number(b) == number(b): return int(f(number(a), number(b)))
        return mk("fcmp " + pred, a, b)
    return g

def to_float(v):      # reinterpret 32 bits as f32
    if v is None: return None
    if type(v) is int: return const(v)
    if v.key[0] == "bits": return v.key[1]
    b = bits_of(v, 32)
    if not any(b[:16]): return mk("widen", from_bits(b[16:]))     # bf16 bits in the high half: the bf16 value in f32
    return mk("float", v)

def to_bits(v):
    if v is None: return None
    if v.key[0] == "const": return v.key[1]
    if v.key[0] == "float": return v.key[1]
    if v.key[0] == "widen": return from_bits([0] * 16 + bits_of(v.key[1], 16)) if isinstance(v.key[1], Term) else v.key[1] << 16
    return mk("bits", v)

def bitcast(src, dst):
    s = src[2] if src[0] == "vec" else src
    d = dst[2] if dst[0] == "vec" else dst
    if s == d or src[0] == "ptr": return lambda v: v
    if src == "i32" and dst == ("vec", 2, "half"):
        return lambda v: tuple(mk("half", from_bits(bits_of(v, 32)[i:i + 16])) for i in (0, 16))
    if src == "i32" and dst == ("vec", 4, "i8"): return lambda v: tuple(from_bits(bits_of(v, 32)[i:i + 8]) for i in (0, 8, 16, 24))
    if src == ("vec", 2, "i16") and dst == ("vec", 2, "half"): return lambda v: tuple(mk("half", x) for x in v)
    if SIZES[s] != SIZES[d]: raise NotImplementedError(f"bitcast {src} to {dst}")
    if s == "i32" and d == "float": return lambda v: each(to_float, v)
    if s == "float" and d == "i32": return lambda v: each(to_bits, v)
    raise NotImplementedError(f"bitcast {src} to {dst}")

def zext(bits): return lambda v: v          # a Term knows its width, the bits above are zero
def trunc(bits): return lambda v: v if v is None else from_bits(bits_of(v, 64)[:bits]) if isinstance(v, Term) else v & (1 << bits) - 1

def select(c, a, b):
    if type(c) is tuple: return tuple(select(*e) for e in zip(c, a, b))
    if type(c) is int: return a if c else b
    if a is b: return a
    if type(a) is tuple and (is_ptr(a) or is_ptr(b)): return a if decide(c) else b        # an address chosen by data is a branch
    if type(a) is tuple: return tuple(select(c, x, y) for x, y in zip(a, b))
    return mk("select", c, a, b)

def gep(p, off): return (p[0], p[1] + off)
class Spot:
    """A byte offset that depends on a symbol, such as a table entry chosen by a weight byte."""
    def __init__(self, at, parts): self.at, self.parts = at, parts
    def __add__(self, o): return Spot(self.at + o.at, self.parts + o.parts) if isinstance(o, Spot) else Spot(self.at + o, self.parts)
    __radd__ = __add__

def step(i, bits, n): return Spot(0, ((i, n),)) if isinstance(i, Term) else signed(i, bits) * n


# ---------------------------------------------------------------- memory

class Fault(Exception): pass

class Memory:
    """One buffer. Cells are keyed by byte offset. Reading an unset cell of an input makes a symbol."""
    def __init__(self, name, input=False, limit=None, bytewise=False):
        self.bytewise, self.shared = bytewise, limit is not None or " local " in name       # memory that ends with the kernel
        self.name, self.input, self.limit, self.cells = name, input, limit, {}
        self.read, self.wrote = {}, {}        # offset -> thread, since the last barrier
        self.group, self.gread, self.gwrote = 0, {}, {}      # offset -> threadgroup, in this dispatch
    def load(self, off, width, who, f32=False):
        """f32 says how the reader sees the 4 bytes: as a float, or as an integer with the same bits."""
        if isinstance(off, Spot):
            parts = sorted(off.parts, key=lambda p: p[0].n)
            if not self.input:      # a small array of the thread's own: the result depends on the index and on every element
                if " local " not in self.name: raise Fault(f"{self.name}: read at an address that depends on data")
                return mk("pick", off.at, *(x for p in parts for x in p), *(c[1] for _, c in sorted(self.cells.items())))
            return mk("at", self.name, off.at, width, *(x for p in parts for x in p))
        if self.limit is not None and not 0 <= off < self.limit: raise Fault(f"{self.name}: read outside at {off}")
        w = self.wrote.get(off)
        if w is not None and w != who: raise Fault(f"{self.name}+{off}: read by {who}, written by {w}, no barrier between")
        if self.gwrote.get(off, self.group) != self.group: raise Fault(f"{self.name}+{off}: read here, written by another threadgroup")
        self.gread[off] = self.group if self.gread.get(off, self.group) == self.group else -1
        r = self.read.get(off)
        self.read[off] = who if r is None or r == who else -1
        c = self.cells.get(off)
        if c is None and self.bytewise and width > 1:       # packed codes: kernels read them as bytes or as words
            return from_bits([(mk("in", self.name, off + i, 1), k) for i in range(width) for k in range(8)])
        if c is None:
            if not self.input:
                # Compilers read ahead and drop the value later. It is a fault once it reaches a branch or a buffer.
                UNSET.append(off); return mk("unset", f"{self.name}+{off}")
            c = (width, mk("in", self.name, off, width), width == 4)
        if c[0] != width: raise Fault(f"{self.name}+{off}: read as {width} bytes, written as {c[0]}")
        return c[1] if c[2] == f32 else to_float(c[1]) if f32 else to_bits(c[1])
    def store(self, off, width, v, who, f32=False):
        if type(v) is Term and v.key[0] == "unset" and not self.shared: raise Fault(f"{v.key[1]}: read before any write, and used in {self.name}+{off}")
        if isinstance(off, Spot):
            if " local " not in self.name: raise Fault(f"{self.name}: write at an address that depends on data")
            parts = [x for p in sorted(off.parts, key=lambda p: p[0].n) for x in p]
            for o, c in list(self.cells.items()): self.cells[o] = (c[0], mk("poke", o - off.at, *parts, c[1], v), c[2])
            return
        if self.limit is not None and not 0 <= off < self.limit: raise Fault(f"{self.name}: write outside at {off}")
        for log, what in ((self.wrote, "written"), (self.read, "read")):
            w = log.get(off)
            if w is not None and w != who: raise Fault(f"{self.name}+{off}: written by {who}, {what} by another thread, no barrier between")
        if self.gwrote.get(off, self.group) != self.group or self.gread.get(off, self.group) != self.group:
            raise Fault(f"{self.name}+{off}: written here, touched by another threadgroup")
        self.wrote[off], self.gwrote[off] = who, self.group
        self.cells[off] = (width, v, f32)
    def fence(self): self.read, self.wrote = {}, {}
    def dispatch(self): self.gread, self.gwrote = {}, {}

def load_vec(p, n, w, who, f32): return tuple(p[0].load(p[1] + i * w, w, who, f32) for i in range(n))
def store_vec(p, v, w, who, f32):
    for i, x in enumerate(v): p[0].store(p[1] + i * w, w, x, who, f32)


# ---------------------------------------------------------------- the 8x8 matrix instructions
# An IR value <64 x float> is one matrix shared by 32 lanes. Lane l holds two elements, columns 2(l%2) + 4(l/8%2) + {0,1}
# of row l%8/2 + 4(l/16). That and the left-to-right fused chain are measured, not documented: probes/chunk-mm.

PAD = (None,) * 62      # a lane sees its two elements first, the rest is not its own

def spot(lane): return lane % 8 // 2 + lane // 16 * 4, lane % 2 * 2 + lane // 8 % 2 * 4

def gather(vals):
    m = [[None] * 8 for _ in range(8)]
    for lane, v in vals.items():
        r, c = spot(lane); m[r][c], m[r][c + 1] = v[:2]
    return m

def scatter(m, lanes):
    out = {}
    for lane in lanes:
        r, c = spot(lane); out[lane] = (m[r][c], m[r][c + 1]) + PAD
    return out

def matrix_op(kind, args, lanes, who):
    """args: lane -> argument tuple. Returns lane -> result."""
    if len(lanes) != 32: raise Fault(f"matrix instruction with {len(lanes)} active lanes")
    if kind == "init":
        d = args[0][0]
        return scatter([[d if r == c else ZERO for c in range(8)] for r in range(8)], lanes)
    if kind in ("load", "store"):
        a = args[lanes[0]]
        for l in lanes:
            if args[l][-4:] != a[-4:]: raise Fault("lanes disagree on a matrix address")
        p, _, step, origin = a[-4:]
        if tuple(origin) != (0, 0): raise NotImplementedError("matrix origin")
        w = a[0] if kind == "load" else 4
        if kind == "load":
            return scatter([[p[0].load(p[1] + w * (c * step[0] + r * step[1]), w, who(lanes[0]), w == 4) for c in range(8)] for r in range(8)], lanes)
        m = gather({l: args[l][0] for l in lanes})
        for r in range(8):
            for c in range(8): p[0].store(p[1] + 4 * (c * step[0] + r * step[1]), 4, m[r][c], who(lanes[0]), True)
        return {l: None for l in lanes}
    wa, wb = args[0][0]
    A, B, D = (gather({l: args[l][i] for l in lanes}) for i in (1, 2, 3))
    if wa: A = [[mk("widen", v) for v in row] for row in A]
    if wb: B = [[mk("widen", v) for v in row] for row in B]
    out = [[None] * 8 for _ in range(8)]
    for r in range(8):
        for c in range(8):
            s = D[r][c]
            for k in range(8): s = mk("fma", A[r][k], B[k][c], s)
            out[r][c] = s
    return scatter(out, lanes)


# ---------------------------------------------------------------- translation of one function

def disassemble(path): return subprocess.run(["xcrun", "metal-objdump", "--disassemble", path], check=True, capture_output=True, text=True).stdout

class Module:
    def __init__(self, text):
        self.text, self.structs, self.globals, self.funcs = text, {}, {}, {}
        for m in re.finditer(r'^(%"[^"]*"|%[\w.]+) = type (.*)$', text, re.M):
            self.structs[m[1]] = Reader(m[2], self.structs).type()
        for m in re.finditer(r"^(@[\w.]+) = .*?addrspace\((\d)\) (?:global|constant) (.*)$", text, re.M):
            self.globals[m[1]] = (int(m[2]), Reader(m[3], self.structs).type())

    def kernel(self, name):
        if name not in self.funcs:
            m = re.search(r"^define [^\n]*@" + re.escape(name) + r"\((.*?)\n(.*?)^\}", self.text, re.M | re.S)
            if not m: raise KeyError(name)
            self.funcs[name] = Function(self, name, m[1], m[2])
        return self.funcs[name]


class Function:
    def __init__(self, mod, name, head, body):
        self.mod, self.name, self.env, self.consts = mod, name, {}, 0
        r = Reader(head, mod.structs); self.params = []
        while not r.eat(")"):
            t = r.type(); r.attrs(); self.params.append((t, r.re(r"%[\w.]+"))); r.eat(",")
        blocks, cur = {}, str(len(self.params)); blocks[cur] = []
        first = cur
        for line in body.split("\n"):
            m = re.match(r"^([\w.]+):", line)
            if m: cur = m[1]; blocks[cur] = []; continue
            line = re.sub(r", ![\w.]+ !\d+", "", line).strip()
            line = re.sub(r"\s+#\d+$", "", line)
            if line: blocks[cur].append(line)
        self.phis, code = {}, {}
        for b, lines in blocks.items():
            self.phis[b] = [self.phi(l) for l in lines if " = phi " in l]
        number = {b: i for i, b in enumerate(blocks)}
        self.number = number
        src = [f"def run(who, lane, G, {', '.join(self.v(p) for _, p in self.params)}):", " if 0: yield", f" b = {number[first]}", " while True:"]
        for b, lines in blocks.items():
            src.append(f"  {'if' if b == first else 'elif'} b == {number[b]}:")
            for l in lines:
                if " = phi " not in l: src += ["   " + s for s in self.inst(l, b)]
        self.source = "\n".join(src)
        env = dict(globals()); env.update(self.env)
        exec(compile(self.source, f"<{name}>", "exec"), env)
        self.run = env["run"]

    def v(self, n): return "v" + re.sub(r"\W", "_", n[1:])
    def bind(self, x):
        self.consts += 1; n = f"k{self.consts}"; self.env[n] = x; return n

    def value(self, r, t):
        """The Python expression for an operand of type t."""
        r.ws(); st = resolve(t, self.mod.structs)
        n = r.re(r"%[\w.]+")
        if n: return self.v(n)
        g = r.re(r"@[\w.]+")
        if g: return f"(G[{g!r}], 0)"
        if r.eat("undef") or r.eat("poison"): return repr((None,) * st[1]) if st[0] == "vec" else "None"
        if r.eat("zeroinitializer"):
            z = "ZERO" if st[2] in ("float",) else "0"
            return "(" + (z + ",") * st[1] + ")"
        if r.eat("<"):
            out = []
            while not r.eat(">"): out.append(self.value(r, r.type())); r.eat(",")
            return "(" + ", ".join(out) + ",)"
        if r.eat("getelementptr"):
            r.eat("inbounds"); r.need("("); e = self.gep(r, ")"); return e
        if r.eat("true"): return "1"
        if r.eat("false"): return "0"
        h = r.re(r"0x[0-9A-Fa-f]+")
        if h: return self.bind(fconst(struct.unpack(">d", bytes.fromhex(h[2:].zfill(16)))[0]))
        n = r.re(r"-?\d+(\.\d+(e[+-]?\d+)?)?")
        if n is None: raise SyntaxError(f"operand at {r.s[r.i:r.i+50]!r}")
        if st == "float": return self.bind(fconst(float(n)))
        if st in ("half", "bfloat"): return self.bind(mk("const " + st, n))
        return str(int(n) & ((1 << BITS[st]) - 1))

    def phi(self, l):
        dst, rest = l.split(" = phi ", 1); r = Reader(rest, self.mod.structs); t = r.type(); src = {}
        while r.eat("["):
            e = self.value(r, t); r.need(","); src[r.re(r"%[\w.]+")[1:]] = e; r.need("]"); r.eat(",")
        return self.v(dst), src

    def jump(self, frm, to):
        ph = self.phis[to]
        s = f"b = {self.number[to]}"
        if ph: s = ", ".join(d for d, _ in ph) + " = " + ", ".join(m[frm] for _, m in ph) + "; " + s
        return s

    def gep(self, r, end=None):
        S = self.mod.structs
        t = r.type(); r.need(","); pt = r.type(); p = self.value(r, pt); at, off, first = 0, [], True
        while r.eat(","):
            it = r.type(); i = self.value(r, it)
            if first: elem, first = t, False
            else:
                t = resolve(t, S)
                if t[0] == "struct":
                    o, t = field(t, int(i), S); at += o; continue
                t = elem = t[2]
            n = size(elem, S)
            if re.fullmatch(r"\d+", i): at += signed(int(i), BITS[it]) * n
            else: off.append(f"step({i}, {BITS[it]}, {n})")
        if end: r.need(end)
        return f"gep({p}, {' + '.join(off + [str(at)])})"

    def scalar_width(self, t):
        t = resolve(t, self.mod.structs)
        if isinstance(t, str): return None, SIZES[t]
        if t[0] == "vec": return t[1], SIZES[t[2]]
        if t[0] == "ptr": return None, 8
        raise NotImplementedError(f"load or store of {t}")

    def inst(self, l, block):
        S = self.mod.structs
        m = re.match(r"(%[\w.]+) = (.*)$", l); dst = self.v(m[1]) if m else None
        r = Reader(m[2] if m else l, S); r.re(r"(tail|musttail|notail) "); op = r.re(r"[a-z_]+")
        if op == "br":
            if r.eat("label"): return [self.jump(block, r.re(r"%[\w.]+")[1:]), "continue"]
            r.need("i1"); c = self.value(r, "i1"); r.need(","); r.need("label"); a = r.re(r"%[\w.]+")[1:]
            r.need(","); r.need("label"); z = r.re(r"%[\w.]+")[1:]
            return [f"if decide({c}): {self.jump(block, a)}", f"else: {self.jump(block, z)}", "continue"]
        if op == "ret": return ["return"]
        if op == "unreachable": return ["raise Fault('unreachable')"]
        if op == "alloca": t = r.type(); return [f"{dst} = (Memory({(self.name + ' local ' + m[1])!r}), 0)"]
        if op in ("getelementptr",): r.eat("inbounds"); return [f"{dst} = {self.gep(r)}"]
        if op == "load":
            r.eat("volatile"); t = r.type(); r.need(","); p = self.value(r, r.type()); return self.load(dst, t, p)
        if op == "store":
            t = r.type(); x = self.value(r, t); r.need(","); p = self.value(r, r.type())
            n, w = self.scalar_width(t)
            if n == 64: x += "[:2]"                              # a matrix: this lane's two elements
            fl = self.is_f32(t)
            return [f"{p}[0].store({p}[1], {w}, {x}, who, {fl})" if n is None else f"store_vec({p}, {x}, {w}, who, {fl})"]
        if op == "call": return self.call(r, dst)
        if op in INT:
            while r.re(r"(nuw|nsw|exact)\b"): pass
            t = r.type(); a = self.value(r, t); r.need(","); b = self.value(r, t)
            f = self.bind(int_op(op, BITS[t[2] if t[0] == "vec" else t]))
            return [f"{dst} = {f}({a}, {b})" if t[0] != "vec" else f"{dst} = each({f}, {a}, {b})"]
        if op in ("fadd", "fsub", "fmul", "fdiv"):
            if r.re(r"(fast|reassoc|contract|nnan|ninf|nsz|arcp|afn)\b"): raise Fault("fast-math flag: " + l)
            t = r.type(); a = self.value(r, t); r.need(","); b = self.value(r, t)
            return [f"{dst} = mk({op!r}, {a}, {b})" if t[0] != "vec" else f"{dst} = each(lambda a, b: mk({op!r}, a, b), {a}, {b})"]
        if op == "fneg": t = r.type(); return [f"{dst} = each(lambda a: mk('fneg', a), {self.value(r, t)})"]
        if op in ("icmp", "fcmp"):
            p = r.re(r"[a-z]+"); t = r.type(); a = self.value(r, t); r.need(","); b = self.value(r, t)
            if op == "fcmp": return [f"{dst} = each({self.bind(fcmp(p))}, {a}, {b})"]
            return [f"{dst} = each({self.bind(icmp(p, BITS[t[2] if t[0] == 'vec' else t] if t[0] != 'ptr' else 64))}, {a}, {b})"]
        if op == "select":
            c = self.value(r, r.type()); r.need(","); a = self.value(r, r.type()); r.need(","); b = self.value(r, r.type())
            return [f"{dst} = select({c}, {a}, {b})"]
        if op in ("zext", "trunc", "sext", "bitcast", "fpext", "fptrunc"):
            t = r.type(); a = self.value(r, t); r.need("to"); u = r.type()
            s, d = (x[2] if x[0] == "vec" else x for x in (t, u))
            if op == "bitcast": f = bitcast(t, u)
            elif op == "zext": f = lambda v: each(zext(BITS[s]), v)
            elif op == "trunc": f = lambda v: each(trunc(BITS[d]), v)
            elif op == "sext": f = lambda v: each(lambda x: signed(x, BITS[s]) & ((1 << BITS[d]) - 1) if type(x) is int else mk(f"sext {s}:{BITS[d]}", x), v)
            else: f = lambda v: each(lambda x: mk("widen" if s == "bfloat" else op + " " + s + " " + d, x), v)
            return [f"{dst} = {self.bind(f)}({a})"]
        if op == "extractelement":
            a = self.value(r, r.type()); r.need(","); i = self.value(r, r.type()); return [f"{dst} = {a}[{i}]"]
        if op == "insertelement":
            a = self.value(r, r.type()); r.need(","); x = self.value(r, r.type()); r.need(","); i = self.value(r, r.type())
            return [f"{dst} = {a}[:{i}] + ({x},) + {a}[{i}+1:]"]
        if op == "shufflevector":
            a = self.value(r, r.type()); r.need(","); z = self.value(r, r.type()); r.need(","); k = self.value(r, r.type())
            return [f"_w = {a} + {z}", f"{dst} = tuple(None if i is None else _w[i] for i in {k})"]
        if op == "freeze": return [f"{dst} = {self.value(r, r.type())}"]
        raise NotImplementedError(l)

    def load(self, dst, t, p):
        n, w = self.scalar_width(t)
        fl = self.is_f32(t)
        if n == 64: return [f"{dst} = load_vec({p}, 2, {w}, who, {fl}) + PAD"]
        return [f"{dst} = {p}[0].load({p}[1], {w}, who, {fl})" if n is None else f"{dst} = load_vec({p}, {n}, {w}, who, {fl})"]

    def is_f32(self, t):
        t = resolve(t, self.mod.structs)
        return (t[2] if t[0] == "vec" else t) == "float"

    def call(self, r, dst):
        rt = r.type(); name = r.re(r"@[\w.]+")[1:]; r.need("("); args = []
        while not r.eat(")"):
            t = r.type(); r.attrs(); args.append(self.value(r, t)); r.eat(",")
        self.sites = getattr(self, "sites", 0) + 1; site = f"{self.name} {self.sites}"
        if name.startswith("llvm.lifetime"): return ["pass"]
        def meet(kind, payload): return [f"{dst or '_'} = yield ({kind!r}, {site!r}, {payload})"]
        if name == "air.wg.barrier": return meet("barrier", "None")
        if name.startswith("___metal_frexp_float"):
            return [f"{args[1]}[0].store({args[1]}[1], 4, mk('frexp exponent:32', {args[0]}), who)", f"{dst} = mk('frexp', {args[0]})"]
        m = re.match(r"air\.simdgroup_matrix_8x8_(init_diag|load|store|multiply_accumulate)(.*)", name)
        if m:
            k, suffix = m.groups()
            if k == "init_diag": return meet("matrix init", f"({args[0]},)")
            if k == "load": return meet("matrix load", f"({2 if 'bf16' in suffix else 4}, {', '.join(args)})")
            if k == "store": return meet("matrix store", f"({', '.join(args)})")
            tys = suffix.split(".")[2:]      # result, A, B, D
            return meet("matrix mac", f"(({'bf16' in tys[0]}, {'bf16' in tys[1]}), {', '.join(args)})")
        m = re.match(r"air\.(simd_\w+)", name)
        if m: return meet(m[1], f"({', '.join(args)}{',' if args else ''})")
        m = re.match(r"air\.convert\.(\w)\.(\w+)\.(\w)\.(\w+)$", name)
        if m:
            dk, d, sk, s = m.groups(); d, s = d.lstrip("v0123456789") if d[0] == "v" else d, s
            sb = int(re.search(r"(\d+)$", s)[1])
            if dk == "u" and sk == "u": return [f"{dst} = each({self.bind(zext(sb))}, {args[0]})"]
            if "bf16" in s: return [f"{dst} = each(lambda x: mk('widen', x), {args[0]})"]
            return [f"{dst} = each(lambda x: mk({name.replace('v2','').replace('v3','').replace('v4','')!r}, x), {args[0]})"]
        # The last compiler stage may round this once or twice. It is its own operation here: we trust that the choice is
        # the same everywhere, and count the places (loose), so that they can be pinned with fma() in the source.
        if name.startswith("llvm.fmuladd."):
            self.loose = getattr(self, "loose", 0) + 1
            return [f"{dst} = each(lambda a, b, c: mk('fmuladd', a, b, c), {', '.join(args)})" if ".v" in name else f"{dst} = mk('fmuladd', {', '.join(args)})"]
        m = re.match(r"llvm\.(usub\.sat|umin|umax|smin|smax)\.i(\d+)$", name)
        if m:
            n, (a, b) = int(m[2]), args[:2]
            return [f"{dst} = " + self.bind(int_fn(m[1], n, {"usub.sat": lambda a, b: max(a - b, 0), "umin": min, "umax": max,
                    "smin": lambda a, b: min(signed(a, n), signed(b, n)), "smax": lambda a, b: max(signed(a, n), signed(b, n))}[m[1]])) + f"({a}, {b})"]
        m = re.match(r"air\.(min|max|clamp)\.([us])\.i32$", name)
        if m:
            s = (lambda v: signed(v, 32)) if m[2] == "s" else (lambda v: v); pick = {"min": min, "max": max, "clamp": lambda a, lo, hi: min(max(a, lo), hi)}[m[1]]
            return [f"{dst} = {self.bind(int_fn(m[1] + m[2], 32, lambda *a: pick(*map(s, a))))}({', '.join(args)})"]
        m = re.match(r"air\.rotate\.(?:v\d)?i(\d+)$", name)
        if m: return [f"{dst} = each({self.bind(rotate(int(m[1])))}, {', '.join(args)})"]
        if name.startswith("air.dot."): return [f"{dst} = mk('dot', *{args[0]}, *{args[1]})"]
        m = re.match(r"air\.(fma|sqrt|exp|log|tanh|fmax|fmin|fabs|rint|ldexp|fast_\w+)\.(v\d)?f32", name)
        if m: return [f"{dst} = each(lambda *a: mk({m[1]!r}, *a), {', '.join(args)})" if m[2] else f"{dst} = mk({m[1]!r}, {', '.join(args)})"]
        if re.search(r"^define [^\n]*@" + re.escape(name) + r"\(", self.mod.text, re.M):
            f = self.bind(lambda *a: self.mod.kernel(name).run(*a))
            return [f"yield from {f}(who, lane, G, {', '.join(args)})"]
        raise NotImplementedError("call " + name)


# ---------------------------------------------------------------- one threadgroup

def simd_op(kind, args, lanes):
    if kind == "simd_is_first": return {l: int(l == lanes[0]) for l in lanes}
    v0 = args[lanes[0]][0]
    if kind in ("simd_sum", "simd_max", "simd_min"):
        if type(v0) is tuple:
            col = [simd_op(kind, {l: (args[l][0][i],) for l in lanes}, lanes)[lanes[0]] for i in range(len(v0))]
            return {l: tuple(col) for l in lanes}
        vals = [args[l][0] for l in lanes]
        if all(type(v) is int for v in vals): x = {"simd_sum": sum, "simd_max": max, "simd_min": min}[kind](vals)
        else: x = mk(kind, tuple(lanes), *vals)      # same lanes, same values: same result. Nothing else is assumed.
        return {l: x for l in lanes}
    if kind == "simd_shuffle":
        vals = [args[l][0] for l in lanes]
        return {l: args[args[l][1]][0] if type(args[l][1]) is int else mk("shuffle", tuple(lanes), args[l][1], *vals) for l in lanes}
    raise NotImplementedError(kind)

def dispatch(mod, name, args, groups, threads, make):
    """Several threadgroups of one dispatch. make(group, tid) gives the per-thread arguments."""
    buffers = [a[0] for a in args if type(a) is tuple]
    for m in buffers: m.dispatch()
    for g in groups:
        for m in buffers: m.group = g
        run_group(mod, name, args, threads, lambda tid: make(g, tid))
    for m in buffers: m.dispatch(); m.group = 0

def run_group(mod, name, args, threads, make):
    """args: buffers and constants by position. make(tid) gives the per-thread arguments that follow them."""
    f = mod.kernel(name)
    G = {g: Memory(g, limit=size(t, mod.structs)) for g, (space, t) in mod.globals.items() if space == 3}
    shared = list(G.values()) + [a[0] for a in args if type(a) is tuple]
    for m in shared: m.fence()
    gens = {t: f.run(t, t % 32, G, *args, *make(t)) for t in range(threads)}
    at, send, count = {}, {t: None for t in gens}, {}
    live = set(gens)
    while live:
        for t in sorted(send):
            try: at[t] = gens[t].send(send[t])
            except StopIteration: live.discard(t); at.pop(t, None)
        send = {}
        if not live: break
        for s in range((threads + 31) // 32):
            here = [t for t in range(s * 32, min(threads, s * 32 + 32)) if t in live]
            busy = [t for t in here if at[t][0] != "barrier"]
            if not busy: continue
            site = at[busy[0]][:2]
            if any(at[t][:2] != site for t in busy): raise Fault(f"{name}: lanes meet at different SIMD operations")
            for t in busy: count[t, site] = count.get((t, site), 0) + 1
            if len({count[t, site] for t in busy}) != 1: raise Fault(f"{name}: lanes meet in different loop rounds")
            lanes, a = [t % 32 for t in busy], {t % 32: at[t][2] for t in busy}
            kind = site[0]
            res = matrix_op(kind[7:], a, lanes, lambda l: s * 32 + l) if kind.startswith("matrix") else simd_op(kind, a, lanes)
            for t in busy: send[t] = res[t % 32]
        if send: continue
        if len({at[t][1] for t in live}) != 1: raise Fault(f"{name}: threads wait at different barriers")
        if len(live) != threads: raise Fault(f"{name}: a barrier that {threads - len(live)} threads never reach")
        for m in shared: m.fence()
        send = {t: None for t in live}


# ---------------------------------------------------------------- launching by argument name

def signature(mod, name):
    """[(kind, argument name, is vector)] from the kernel's metadata."""
    md = getattr(mod, "md", None)
    if md is None: md = mod.md = dict(re.findall(r"^(!\d+) = (.*)$", mod.text, re.M))
    line = next(l for l in md.values() if re.search(r"@" + re.escape(name) + r", !\d+, !\d+\}$", l))
    out = []
    for ref in re.findall(r"!\d+", md[re.search(r"(!\d+)\}$", line)[1]]):
        e = md[ref]; ty = re.search(r'"air\.arg_type_name", !"([^"]*)"', e)[1]
        out.append((re.search(r'!"air\.([a-z_]+)"', e)[1], re.search(r'"air\.arg_name", !"([^"]*)"', e)[1], ty[-1] in "234"))
    return out

def constants(*vals):
    m = Memory("args")
    for i, v in enumerate(vals): m.cells[i * 4] = (4, v, isinstance(v, Term))
    return (m, 0)

def launch(mod, name, args, groups, threads):
    """args by the names used in the Metal source. A tuple of numbers becomes a constant buffer. groups: (x, y) positions."""
    sig = signature(mod, name); buffers = []
    for kind, arg, _ in sig:
        if kind == "buffer":
            v = args[arg]; buffers.append(v if is_ptr(v) else (v, 0) if isinstance(v, Memory) else constants(*v))
    def make(g, tid):
        x, y = g
        val = {"threadgroup_position_in_grid": (x, y), "thread_position_in_grid": (x * threads + tid, y), "thread_position_in_threadgroup": (tid, 0),
               "thread_index_in_threadgroup": (tid, 0), "thread_index_in_simdgroup": (tid % 32, 0), "simdgroup_index_in_threadgroup": (tid // 32, 0),
               "threads_per_threadgroup": (threads, 1), "simdgroups_per_threadgroup": ((threads + 31) // 32, 1)}
        return tuple(val[k] if vec else val[k][0] for k, _, vec in sig if k != "buffer")
    dispatch(mod, name, buffers, groups, threads, make)
