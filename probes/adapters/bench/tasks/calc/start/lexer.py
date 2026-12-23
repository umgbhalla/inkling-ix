import re

class CalcError(Exception):
    pass

TOKEN = re.compile(r"\s*(?:(\d+(?:\.\d+)?)|(.))")

def tokens(text):
    out = []
    for number, other in TOKEN.findall(text):
        if number:
            out.append(("num", float(number)))
        elif other in "+-*/()":
            out.append((other, other))
        else:
            raise CalcError("bad character " + other)
    out.append(("end", None))
    return out
