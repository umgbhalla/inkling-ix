from parser import Parser
from lexer import CalcError

def run(node):
    if isinstance(node, float):
        return node
    op, a, b = node
    a, b = run(a), run(b)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    return a / b

def evaluate(text):
    p = Parser(text)
    return run(p.expr())
