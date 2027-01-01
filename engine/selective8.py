"""Narrow proof obligations. No import, eval, or execution of candidate code."""

import ast, math, re
from .behavior import bind, params
from .ground8 import digest

SYMBOL = {
    "_": ("underscore", "low line", "underbar"),
    " ": ("space", "blank"),
    "-": ("dash", "hyphen", "minus sign"),
    ".": ("period", "dot"),
    "+": ("plus", "plus sign"),
    ",": ("comma",),
    "/": ("slash", "forward slash"),
    "\\": ("backslash",),
    ":": ("colon",),
    ";": ("semicolon",),
    "|": ("pipe", "vertical bar"),
    "\t": ("tab",),
    "\n": ("newline", "line break"),
    "#": ("hash",),
    "*": ("asterisk",),
}
UNCERTAIN = re.compile(
    r"\b(maybe|might|perhaps|possibly|would|could|unsure|suppose|someone|instead of|rather than|is it|if|unless|except when|sometimes)\b|\?",
    re.I,
)


def atoms(text):
    chunks = re.split(
        r"(?<=[.!?;])\s+|,\s+(?=and it\b|then it\b)|\s+(?:but|whereas|however|and then)\s+|\s+and\s+(?=(?:also\s+)?(?:it\s+|ascii\s+(?:encoding|decoding)|encod\w+|decod\w+|replac\w+|convert\w+|throw\w+|raise\w+|return\w+|treat\w+|write\w+|save\w+|log\w+|store\w+))",
        text,
        flags=re.I,
    )
    return [x.strip() for x in chunks if x.strip()][:24]


def tokens_for(s):
    names = [re.escape(n) + r"s?" for n in SYMBOL.get(s, ())]
    names += [
        "["
        + re.escape("'\"" + chr(96))
        + "]"
        + re.escape(s)
        + "["
        + re.escape("'\"" + chr(96))
        + "]"
    ]
    return r"(?<!\w)(?:" + "|".join(names) + r")(?!\w)"


def roles(text, old, new):
    if not old or not new or old == new or UNCERTAIN.search(text):
        return None
    # Parse exactly two role-bearing slots. Do not infer a direction from co-occurrence.
    mapped = text.lower()
    if re.search(
        r"\b(?:another|separate|other|helper|downstream|caller|callee|elsewhere|prior to|before|after|then)\b",
        mapped,
    ):
        return None
    if old not in SYMBOL or new not in SYMBOL:
        return None
    pattern = re.compile(f"(?P<L>{tokens_for(old)})|(?P<R>{tokens_for(new)})")
    words = list(pattern.finditer(mapped))
    if len(words) != 2 or words[0].lastgroup == words[1].lastgroup:
        return None
    a, b = words
    lead = mapped[: a.start()].strip()
    mid = mapped[a.end() : b.start()].strip()
    end = mapped[b.end() :].strip(" ,;.!")
    if end and not re.fullmatch(
        r"(?:instead|everywhere|in (?:the )?(?:string|input|text|name)|and leaves (?:everything else|other characters) (?:unchanged|alone))",
        end,
    ):
        return None
    neg = r"(?:not|never|doesn't|don't|isn't|aren't|does not|do not)"
    qualifier = r"(?:(?:each|every|an?|the|all|any|all the)\s*)?"
    verbs = r"(?:replace[sd]?|convert[sed]*|turns?|change[sd]?|map[sp]*|rewrite[sd]?|swap[sp]*|substitute[sd]?|translate[sd]?)"
    active = re.fullmatch(
        r"(?:(?:it|this|the function|the routine|the method)\s+)?(?:(?:does|will|also)\s+)?(?:(?P<neg>"
        + neg
        + r")\s+)?(?P<v>"
        + verbs
        + r")\s+"
        + qualifier,
        lead + " ",
    )
    passive = re.fullmatch(
        r"(?:(?:are|is|get|gets|will be|are being|is being)\s+)?(?:(?P<neg>"
        + neg
        + r")\s+)?(?P<v>turned|turns?|converted|changed|becomes?|replaced|substituted|mapped|swapped|translated|rewritten)(?:\s+(?P<prep>into|to|with|by|for|as))?\s*"
        + qualifier,
        mid,
    )
    invert = False
    if active:
        prep = re.fullmatch(r"(with|by|into|to|for|as)\s*" + qualifier, mid)
        if not prep:
            return None
        if prep[1] == "for":
            if active["v"].startswith("substitut"):
                invert = True
            elif not active["v"].startswith("swap"):
                return None
        negative = bool(active["neg"])
    elif passive and re.fullmatch(qualifier, lead):
        if not passive["prep"] and not passive["v"].startswith("become"):
            return None
        if passive["prep"] == "for":
            if passive["v"] != "substituted":
                return None
            invert = True
        negative = bool(passive["neg"])
    else:
        return None
    forward = (a.lastgroup == "L") != invert
    return dict(
        operation="substitute",
        subject=old if forward else new,
        object=new if forward else old,
        negated=negative,
        voice="active" if active else "passive or intransitive",
        forward=forward,
    )


def scope(ref):
    fn = ast.parse(ref["quote"]).body[0]
    if not isinstance(fn, ast.FunctionDef):
        return None
    if ast.get_docstring(fn):
        fn.body = fn.body[1:]
    return ast.increment_lineno(fn, ref["start_line"] - 1)


def fact(ref, fn, node, kind, **data):
    a = node.lineno
    b = node.end_lineno
    text = "\n".join(ref["quote"].splitlines()[a - ref["start_line"] : b - ref["start_line"] + 1])
    return dict(
        repo=ref["repo"],
        path=ref["path"],
        function=fn.name,
        start_line=a,
        end_line=b,
        source=text,
        hash=digest(text),
        kind=kind,
        **data,
    )


def simple_replacement(ref, fn):
    if len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return):
        return
    x = fn.body[0].value
    if not (
        isinstance(x, ast.Call)
        and isinstance(x.func, ast.Attribute)
        and x.func.attr == "replace"
        and isinstance(x.func.value, ast.Name)
        and x.func.value.id in params(fn)
        and len(x.args) == 2
        and not x.keywords
        and all(
            isinstance(a, ast.Constant) and type(a.value) == str and len(a.value) == 1
            for a in x.args
        )
    ):
        return
    p = next((v for v in fn.args.args + fn.args.posonlyargs if v.arg == x.func.value.id), None)
    if p is None or (p.annotation and ast.unparse(p.annotation) not in ("str", "'str'")):
        return
    return fact(
        ref,
        fn,
        x,
        "substitute",
        old=x.args[0].value,
        new=x.args[1].value,
        receiver=x.func.value.id,
        assumption="built-in string argument and normal return",
    )


def type_conversions(ref, fn):
    out = []
    if not fn.body or not isinstance(fn.body[0], ast.If):
        return []
    test = fn.body[0]
    subject = None
    while True:
        t = test.test
        if not (
            isinstance(t, ast.Call)
            and isinstance(t.func, ast.Name)
            and t.func.id == "isinstance"
            and len(t.args) == 2
            and all(isinstance(y, ast.Name) for y in t.args)
            and t.args[0].id in params(fn)
            and t.args[1].id in ("str", "bytes")
        ):
            return []
        name, typ = (a.id for a in t.args)
        if subject and name != subject:
            return []
        subject = name
        if len(test.body) != 1:
            return []
        n = test.body[0]
        if isinstance(n, ast.Try):
            if (
                len(n.body) != 1
                or n.finalbody
                or n.orelse
                or any(isinstance(s, ast.Call) for h in n.handlers for s in ast.walk(h))
            ):
                return []
            n = n.body[0]
        x = getattr(n, "value", None)
        if not (
            isinstance(n, (ast.Expr, ast.Return, ast.Assign))
            and isinstance(x, ast.Call)
            and isinstance(x.func, ast.Attribute)
            and ast.unparse(x.func.value) == name
            and x.func.attr in ("encode", "decode")
            and all(isinstance(s, ast.Constant) for s in x.args)
            and not x.keywords
        ):
            return []
        out.append(
            fact(
                ref,
                fn,
                x,
                "conversion",
                guard=ast.unparse(t),
                input=typ,
                operation=x.func.attr,
                receiver=name,
            )
        )
        if len(test.orelse) != 1 or not isinstance(test.orelse[0], ast.If):
            break
        test = test.orelse[0]
    if len({x["input"] for x in out}) != len(out):
        return []
    if any(
        isinstance(s, ast.Attribute) and s.attr in ("encode", "decode")
        for n in [*test.orelse, *fn.body[1:]]
        for s in ast.walk(n)
    ):
        return []
    return out


def conversion_claim(raw):
    t = raw.lower().strip(" .")
    if UNCERTAIN.search(t):
        return None
    t = re.sub(
        r"^for (strings?|text|bytes?) it checks that (encoding|decoding) as ascii works$",
        r"\2 on \1",
        t,
    )
    m = re.fullmatch(
        r"(?:(?:it|also|the function)\s+)?(?:(never|does not|doesn\'t)\s+)?(?:tries\s+)?(?:ascii\s+)?(encod|decod)(?:e|es|ing)(?:\s+(?:on|the))?\s+(strings?|str|text|bytes?)(?: (?:as|with|using|to|from) (?:ascii|utf-8))?",
        t,
    )
    if m:
        neg, op, typ = m.groups()
    else:
        m = re.fullmatch(
            r"(strings?|text|str|bytes?)\s+(?:are|is|get|gets)\s+(?:(not|never)\s+)?(?:ascii\s+)?(encod|decod)ed(?: as ascii)?",
            t,
        )
        if not m:
            return None
        typ, neg, op = m.groups()
    return dict(
        operation=op + "e", subject="bytes" if typ.startswith("byte") else "str", negated=bool(neg)
    )


NUMBERS = {
    "negative zero": -0.0,
    "positive zero": 0.0,
    "zero": 0.0,
    "negative infinity": -math.inf,
    "positive infinity": math.inf,
    "infinity": math.inf,
    "nan": math.nan,
    "-0.0": -0.0,
    "0.0": 0.0,
    "-0": -0.0,
}


def number_path(fn, value):
    """Interpret only pure numeric predicates and literal returns, never invoke repository code."""
    args = params(fn)
    if len(args) != 1:
        return None

    def expr(n):
        if isinstance(n, ast.Name) and n.id == args[0]:
            return value
        if isinstance(n, ast.Constant) and type(n.value) in (int, float, bool):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            return not expr(n.operand)
        if isinstance(n, ast.Call) and len(n.args) == 1 and not n.keywords:
            f = {
                "math.isnan": math.isnan,
                "math.isinf": math.isinf,
                "math.isfinite": math.isfinite,
            }.get(ast.unparse(n.func))
            if f:
                return f(expr(n.args[0]))
        if isinstance(n, ast.BoolOp):
            bits = [expr(x) for x in n.values]
            return all(bits) if isinstance(n.op, ast.And) else any(bits)
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            a, b = expr(n.left), expr(n.comparators[0])
            return {
                "Lt": a < b,
                "Gt": a > b,
                "LtE": a <= b,
                "GtE": a >= b,
                "Eq": a == b,
                "NotEq": a != b,
            }[type(n.ops[0]).__name__]
        raise ValueError("unsupported expression")

    todo = list(fn.body)
    guards = []
    while todo:
        n = todo.pop(0)
        if (
            isinstance(n, ast.Return)
            and isinstance(n.value, ast.Constant)
            and type(n.value.value) in (str, bool, int)
        ):
            return n, n.value.value, guards
        if not isinstance(n, ast.If):
            return None
        try:
            flag = bool(expr(n.test))
        except (KeyError, ValueError, OverflowError, TypeError):
            return None
        guards.append(dict(line=n.lineno, predicate=ast.unparse(n.test), taken=flag))
        todo = (n.body if flag else n.orelse) + todo
    return None


def numeric_claim(ref, fn, raw):
    t = raw.lower().strip(" .")
    names = "|".join(re.escape(x) for x in sorted(NUMBERS, key=len, reverse=True))
    m = re.fullmatch(
        r"(?:(?:it|the function)\s+)?(?:also\s+)?(?:treats?|handles?|classifies?|maps?|formats?) ("
        + names
        + r") (?:as|like|to|the same as) ("
        + names
        + r")",
        t,
    )
    if not m:
        return None
    x, y = m.groups()
    a, b = number_path(fn, NUMBERS[x]), number_path(fn, NUMBERS[y])
    if a is None or b is None:
        return None
    facts = [
        fact(ref, fn, n, "numeric output", input=k, output=v, guards=g)
        for k, (n, v, g) in [(x, a), (y, b)]
    ]
    return (
        dict(operation="equivalent output", subject=x, object=y),
        facts,
        "SUPPORTED" if a[1] == b[1] else "CONTRADICTED",
    )
