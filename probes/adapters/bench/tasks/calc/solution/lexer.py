import re

class CalcError(Exception):
    pass

def tokens(text):
    out = []
    i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1; continue
        m = re.match(r"\d+(?:\.\d+)?", text[i:]) or re.match(r"[A-Za-z_]\w*", text[i:])
        if m:
            s = m.group(); i += len(s)
            out.append(("num", float(s)) if s[0].isdigit() else ("name", s))
        elif text[i] in "+-*/()^,":
            out.append((text[i], text[i])); i += 1
        else:
            raise CalcError("bad character")
    return out + [("end", None)]
