from lexer import tokens, CalcError

def evaluate(text):
    t = tokens(text); i = 0
    def take(k=None):
        nonlocal i
        x = t[i]
        if k and x[0] != k: raise CalcError("expected " + k)
        i += 1
        return x
    def expr():
        v = term()
        while t[i][0] in ("+", "-"):
            v = v + term() if take()[0] == "+" else v - term()
        return v
    def term():
        v = unary()
        while t[i][0] in ("*", "/"):
            if take()[0] == "*": v *= unary()
            else:
                d = unary()
                if d == 0: raise CalcError("zero")
                v /= d
        return v
    def unary():
        if t[i][0] == "-":
            take(); return -unary()
        b = atom()
        if t[i][0] == "^":
            take()
            try: return b ** unary()
            except ZeroDivisionError: raise CalcError("zero")
        return b
    def atom():
        k, v = take()
        if k == "num": return v
        if k == "(":
            v = expr(); take(")"); return v
        if k == "name" and v in ("min", "max", "abs"):
            take("("); a = [expr()]
            while t[i][0] == ",":
                take(); a.append(expr())
            take(")")
            if v == "abs" and len(a) != 1: raise CalcError("count")
            return abs(a[0]) if v == "abs" else min(a) if v == "min" else max(a)
        raise CalcError("unexpected")
    v = expr(); take("end")
    return v
