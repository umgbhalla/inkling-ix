from lexer import tokens, CalcError

class Parser:
    def __init__(self, text):
        self.toks = tokens(text)
        self.i = 0

    def peek(self):
        return self.toks[self.i][0]

    def take(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def expr(self):
        left = self.term()
        while self.peek() in "+-":
            op = self.take()[0]
            left = (op, left, self.term())
        return left

    def term(self):
        left = self.atom()
        while self.peek() in "*/":
            op = self.take()[0]
            left = (op, left, self.atom())
        return left

    def atom(self):
        kind, value = self.take()
        if kind == "num":
            return value
        if kind == "(":
            e = self.expr()
            if self.take()[0] != ")":
                raise CalcError("expected )")
            return e
        raise CalcError("unexpected " + kind)
