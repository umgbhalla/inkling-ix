"""Compare the two prompt attention entry points in metal-objdump output.

Only the grid prefix and the KV index formulas in Address.lean can differ
as instructions. Unexpected IR shapes fail instead of silently skipping them.
"""
from pathlib import Path
import re
import sys


def need(condition, message):
    if not condition:
        raise ValueError(message)


def entry(module, name):
    pattern = rf"^define (?:weak_odr )?void @{name}(\([^\n]+\{{)\n(.*?)^}}"
    matches = re.findall(pattern, module, flags=re.M | re.S)
    need(len(matches) == 1, f"expected one definition for {name}")
    signature, body = matches[0]
    lines = [s.partition(";")[0].strip() for s in body.splitlines()]
    return signature, [s for s in lines if s]


def remove_prefix(lines, compact):
    # The three final parameters are the group ID, SIMD group and lane.
    need(lines[-1] == "ret void" and re.fullmatch(r"\d+:", lines[-2]), "unexpected return")
    names = {i: f"arg{i}" for i in range(12) if i != 9}
    names[13] = "kv"
    if compact:
        prefix = ["%13 = and i32 %9, 7", "%14 = lshr i32 %9, 3"]
        names.update({12: "entry", 14: "token"})
    else:
        end = lines[-2][:-1]
        prefix = ["%13 = urem i32 %9, 24", "%14 = icmp ugt i32 %13, 7",
                  f"br i1 %14, label %{end}, label %15", "15:", "%16 = udiv i32 %9, 24"]
        names.update({15: "entry", 16: "token"})
    need(lines[:len(prefix)] == prefix, "unrecognized grid or inactive group exit")
    return lines[len(prefix):], names


def indices(lines, compact):
    # At each K/V access the original index is ((row * 8 + kv) * 32 + lane).
    # The compact version hoists (kv * 32 + lane). This is the sole flagged
    # shift we remove. The head is in range, as proved by shiftFits.
    heads, bases = set(), set()
    addresses = 0
    result = []
    it = iter(lines)
    for s in it:
        if compact:
            head = re.fullmatch(r"(%\d+) = shl nuw nsw i32 %13, 5", s)
            if head:
                heads.add(head[1])
                continue
            base = re.fullmatch(r"(%\d+) = add i32 (%\d+), %11", s)
            if base and base[2] in heads:
                heads.remove(base[2])
                bases.add(base[1])
                continue
        first = re.fullmatch(r"(%\d+) = shl i32 (%\d+), " + ("8" if compact else "3"), s)
        if not first:
            result.append(s)
            continue
        if compact:
            last = re.fullmatch(rf"(%\d+) = add i32 (%\d+), {first[1]}", next(it, ""))
            need(last and last[2] in bases, "unexpected compact KV offset")
            bases.remove(last[2])
        else:
            kv = re.fullmatch(rf"(%\d+) = add i32 {first[1]}, %13", next(it, ""))
            need(kv, "unexpected KV head")
            vector = re.fullmatch(rf"(%\d+) = shl i32 {kv[1]}, 5", next(it, ""))
            need(vector, "unexpected KV vector width")
            last = re.fullmatch(rf"(%\d+) = add i32 {vector[1]}, %11", next(it, ""))
            need(last, "unexpected KV lane")
        result.append(f"{last[1]} = kv_index {first[2]}, %13, %11")
        addresses += 1
    need(not heads and not bases and addresses == 5, "incomplete KV normalization")
    return result


def module_info(module, name, body):
    # Include the reflected argument layout, compile options and metadata
    # reachable from the instructions. Give distinct nodes stable IDs on
    # first use, before descending, since alias and loop scopes can cycle.
    nodes = dict(re.findall(r"^!(\d+) = (.+)$", module, flags=re.M))
    kernel_ids, = re.findall(r"^!air\.kernel = !\{(.+)\}$", module, flags=re.M)
    kernel, = [n for n in re.findall(r"!(\d+)", kernel_ids) if f"@{name}," in nodes[n]]
    options, = re.findall(r"^!air\.compile_options = (.+)$", module, flags=re.M)
    order, definitions = {}, []

    def number(match):
        key = match[1]
        if key not in order:
            i = len(order)
            order[key] = f"!{i}"
            definitions.append("")
            value = nodes[key].replace(f"@{name},", "@kernel,")
            value = value.replace(f'"air-alias-scopes({name})"', '"air-alias-scopes(kernel)"')
            definitions[i] = re.sub(r"!(\d+)\b", number, value)
        return order[key]

    text = re.sub(r"!(\d+)\b", number, f"!{kernel} {options}\n{body}")
    header = re.findall(r"^(?:target |%struct\.|declare |attributes #).+$", module, flags=re.M)
    return (header, definitions), text.splitlines()


def baseline_abi(signature):
    # The non-template baseline has stronger inferred pointer restrictions.
    # Permit their removal only, checking the expected attributes by slot.
    args = signature.split(", ")
    for i, mode in enumerate(["readonly "] * 6 + ["", "writeonly ", "readonly "]):
        old = "nocapture noundef " + mode
        need(args[i].count(old) == 1, "unknown baseline pointer attributes")
        args[i] = args[i].replace(old, "noundef ")
    return ", ".join(args)


def normalize(module, name, compact, baseline=False):
    signature, lines = entry(module, name)
    # Intrinsic declarations can renumber attribute groups. Compare their
    # definitions in module_info, and require a convergent entry point.
    attrs = re.search(r"i32 noundef %9, i32 noundef %10, i32 noundef %11\) local_unnamed_addr #(\d+) \{$", signature)
    need(attrs, "unexpected group arguments")
    need(re.search(rf"^attributes #{attrs[1]} = \{{ convergent mustprogress nounwind ", module, re.M),
         "unexpected function attributes")
    if baseline:
        signature = baseline_abi(signature)
    lines, names = remove_prefix(lines, compact)
    lines = indices(lines, compact)

    # Assign names in definition order. References to removed temporaries,
    # or direct uses of the original group number, must fail.
    for i, line in enumerate(lines):
        label = re.fullmatch(r"(\d+):", line)
        value = re.match(r"%(\d+) = ", line)
        if label or value:
            n = int((label or value)[1])
            need(n not in names, "duplicate definition")
            names[n] = f"v{i}"
            if label:
                lines[i] = f"v{i}:"

    # Keep distinct threadgroup variables distinct. The compiler mangles
    # their names with the specialization. Check storage types and alignment.
    text = "\n".join(lines)
    globals_ = {}
    for symbol in sorted(set(re.findall(r"@_ZZ15attention_chunk\w+", text))):
        suffix = re.search(r"(4tops|4accs|2zs)$", symbol)
        need(suffix and suffix[1] not in globals_, f"unexpected shared variable {symbol}")
        decl, = re.findall(rf"^{symbol} = (.+)$", module, flags=re.M)
        globals_[suffix[1]] = decl
        text = text.replace(symbol, "@" + suffix[1])
    need(set(globals_) == {"4tops", "4accs", "2zs"}, "missing shared variable")

    def use(match):
        number = int(match[1])
        need(number in names, f"unaccounted register %{number}")
        return "%" + names[number]

    text = re.sub(r"%(\d+)\b", use, text)
    info, body = module_info(module, name, text)
    return [signature, *sorted(globals_.items()), info, *body]


def compare(base, current):
    expected = normalize(base, "attention_chunk", False, baseline=True)
    for name in ("attention_chunk", "attention_chunk_compact"):
        actual = normalize(current, name, name.endswith("_compact"))
        for i, (x, y) in enumerate(zip(expected, actual)):
            if x != y:
                detail = "module declarations or metadata" if i == 4 else f"{x}\n{y}"
                raise ValueError(f"{name} mismatch at item {i}\n{detail}")
        need(len(actual) == len(expected), f"{name} instruction count changed")
    return expected


if __name__ == "__main__":
    base, current = (Path(p).read_text() for p in sys.argv[1:])
    result = compare(base, current)
    print(f"Both compiled layouts match the baseline in {len(result)-6} normalized IR lines [M].")
