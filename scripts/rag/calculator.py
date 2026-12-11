"""A small, safe calculator the model can call while it answers (run_exam.py --calc).

    python3 -I scripts/rag/calculator.py "1500000*13/113"     # try it
    python3 -I scripts/rag/calculator.py --test               # run the tests

Only numbers, + - * / // % ** and brackets, and the functions min, max, round and abs are allowed. No names, no
attributes, nothing else, so no code can run. "13%" is read as 13/100, and Nepali digits and number commas
("1,50,000") are accepted.
"""
import ast
import operator
import re
import sys

TOOL = {"type": "function", "function": {
    "name": "calculate",
    "description": "Work out an arithmetic expression exactly. Use it for every multiplication, division, "
                   "percentage and sum in your working. Example: 1500000*13/113",
    "parameters": {"type": "object", "required": ["expression"], "properties": {
        "expression": {"type": "string", "description": "Numbers, + - * / ( ), and min, max, round, abs. "
                                                       "No units or words. Example: (850000-500000)*0.1"}}}}}
# Added to the system prompt when the calculator is on
PROMPT = ("\n\nYou have a calculate tool. Call it for every multiplication, division, percentage and sum in your "
          "working, and copy its result exactly. Never do arithmetic in your head.")

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
       ast.UAdd: operator.pos, ast.USub: operator.neg}
FUNCS = {"min": min, "max": max, "round": round, "abs": abs}
NE_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
MAX_LEN, MAX_POWER, MAX_VALUE = 400, 12, 1e15


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > MAX_POWER or abs(left) > MAX_VALUE):
            raise ValueError("power too large")
        value = OPS[type(node.op)](left, right)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        value = OPS[type(node.op)](_eval(node.operand))
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS
          and not node.keywords and node.args):
        value = FUNCS[node.func.id](*[_eval(a) for a in node.args])
    else:
        raise ValueError("only numbers, + - * / ( ) and min, max, round, abs are allowed")
    if isinstance(value, complex) or abs(value) > MAX_VALUE:
        raise ValueError("result out of range")
    return value


def clean(expression):
    e = str(expression).translate(NE_DIGITS).replace("×", "*").replace("÷", "/").replace("−", "-")
    e = re.sub(r"(?i)\brs\.?\s*|रु\.?\s*", "", e)  # "Rs 50,000"
    e = re.sub(r"(?<=\d),(?=\d)", "", e)  # number commas: 1,50,000 -> 150000 (max(1,2) keeps its comma after "(")
    e = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", e)  # 13% -> (13/100)
    return e.strip()


def calculate(expression):
    """The result as text, or an error message the model can act on. Never raises."""
    e = clean(expression)
    if not e or len(e) > MAX_LEN:
        return "error: give one arithmetic expression (at most 400 characters)"
    try:
        value = _eval(ast.parse(e, mode="eval"))
    except ZeroDivisionError:
        return "error: division by zero"
    except (ValueError, SyntaxError, TypeError) as err:
        return f"error: {err}. Write plain numbers and + - * / ( ), for example 1500000*13/113"
    value = round(float(value), 2)
    text = f"{value:,.2f}".rstrip("0").rstrip(".")
    return f"{e} = {text}"


def test():
    cases = {"1500000*13/113": "1500000*13/113 = 172,566.37", "(850000-500000)*0.1": "(850000-500000)*0.1 = 35,000",
             "1,50,000 * 15%": "150000 * (15/100) = 22,500", "Rs 20,000 + Rs 5,000": "20000 + 5000 = 25,000",
             "१२००००*०.०१": "120000*0.01 = 1,200", "max(0, 30000-50000)": "max(0, 30000-50000) = 0",
             "round(1234.567, 1)": "round(1234.567, 1) = 1,234.6", "-5+2": "-5+2 = -3", "2**10": "2**10 = 1,024"}
    for expr, want in cases.items():
        got = calculate(expr)
        assert got == want, (expr, got, want)
    for bad in ["__import__('os')", "open('x')", "a+1", "2**100", "9**9**9", "1/0", "[1,2]", "max(x=1)",
                "(1).real", "lambda: 1", "", "1" * 500]:
        got = calculate(bad)
        assert got.startswith("error"), (bad, got)
    print(f"calculator: {len(cases)} sums right, 12 unsafe or broken inputs refused")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        test()
    elif len(sys.argv) == 2:
        print(calculate(sys.argv[1]))
    else:
        sys.exit(__doc__)
