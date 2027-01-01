"""One complete concrete binding. Only questions explicitly asking for a result qualify."""

import ast
import re
from .predicate_paths import trace, safe, Unknown
from .value_grades import equal


def literal(n, depth=0):
    if depth > 4:
        raise Unknown
    if isinstance(n, ast.Constant):
        return safe(n.value)
    if (
        isinstance(n, ast.UnaryOp)
        and isinstance(n.op, ast.USub)
        and isinstance(n.operand, ast.Constant)
        and type(n.operand.value) in (int, float)
    ):
        return safe(-n.operand.value)
    if isinstance(n, (ast.Tuple, ast.List)):
        seq = [literal(x, depth + 1) for x in n.elts]
        return safe(tuple(seq) if isinstance(n, ast.Tuple) else seq)
    raise Unknown


def concrete(fn, q):
    identifier = re.escape(fn.name)
    patterns = [
        rf"for {identifier} (?:with|given) (.+), what (?:is the (?:result|return value|output)|does it return)\?",
        rf"what (?:does|will) {identifier} (?:return|output) (?:if|when|given|with) (.+)\?",
        rf"what (?:does|will) {identifier}\((.*)\) return\?",
    ]
    for pattern in patterns:
        bound = re.fullmatch(pattern, q.strip().replace(chr(96), ""), re.I)
        if bound:
            break
    else:
        return
    if fn.args.vararg or fn.args.kwarg or fn.args.posonlyargs:
        return
    names = [x.arg for x in fn.args.args]
    try:
        parsed = ast.parse("probe(" + bound[1] + ")", mode="eval").body
        if (
            not isinstance(parsed, ast.Call)
            or not isinstance(parsed.func, ast.Name)
            or parsed.func.id != "probe"
        ):
            return
        if len(parsed.args) > len(names):
            return
        values = {n: literal(val) for n, val in zip(names, parsed.args)}
        for k in parsed.keywords:
            if not k.arg or k.arg in values:
                return
            values[k.arg] = literal(k.value)
        if values.keys() != set(names + [x.arg for x in fn.args.kwonlyargs]):
            return
    except (SyntaxError, Unknown, RecursionError, ValueError):
        return
    path = trace(fn, params=values)
    if (
        path["status"] != "resolved"
        or path["exception"]
        or any("call" in e for e in path["effects"])
    ):
        return
    return dict(params=values, **path)


def output_claim(a, expected):
    sentence = (
        re.split(
            r"(?<=[.!?])\s+|;|\s+(?:and|but) (?:also |then )?", a.strip(), maxsplit=1, flags=re.I
        )[0]
        .strip()
        .rstrip(".")
    )
    raw = re.sub(
        r"^(?:(?:it |the function )?(?:returns?|yields?|produces?|gives back)|(?:the )?(?:return value|result|output|answer) (?:is|will be)|you (?:get|receive)|this evaluates to)\s+",
        "",
        sentence,
        flags=re.I,
    )
    raw = re.sub(r"\s+(?:is returned|comes back)$", "", raw, flags=re.I).strip().strip(chr(96))
    symbols = {
        "true": True,
        "false": False,
        "none": None,
        "null": None,
        "nothing": None,
        "zero": 0,
        "one": 1,
        "two": 2,
        "three": 3,
        "negative one": -1,
        "minus one": -1,
    }
    try:
        val = (
            symbols[raw.lower()]
            if raw.lower() in symbols
            else literal(ast.parse(raw, mode="eval").body)
        )
    except (Unknown, SyntaxError, RecursionError, ValueError):
        return
    return sentence, equal(val, expected), repr(val)
