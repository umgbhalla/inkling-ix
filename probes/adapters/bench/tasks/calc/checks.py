from calc import evaluate
from lexer import CalcError
def bad(s):
    try: evaluate(s)
    except CalcError: return True
    return False
C=[lambda:evaluate("1+2*3")==7,lambda:evaluate("-2^2")==-4,lambda:evaluate("2^3^2")==512,lambda:evaluate("2^-1")==0.5,lambda:evaluate("2*-3")==-6,lambda:evaluate("--4")==4,lambda:evaluate("(-2)^2")==4,
lambda:evaluate("max(1, 2+3, min(9,4))")==5,lambda:evaluate("-abs(-3)*2")==-6,lambda:evaluate("min(7)")==7,lambda:evaluate("8/2/2")==2,lambda:evaluate("10-4-3")==3,
lambda:bad("1 2"),lambda:bad("(1"),lambda:bad("1/0"),lambda:bad("abs(1,2)"),lambda:bad("max()"),lambda:bad("foo(1)"),lambda:bad(""),lambda:bad("1+"),lambda:bad("min(1,)"),lambda:bad("2)")]