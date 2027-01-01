"""A deliberately closed CPU evaluator. No evaluation or import of repository code.

Only single-argument scalar decisions with explicit inputs are interpreted. If
either question or answer cannot be fully parsed this supplies no verdict.
"""

import ast
import operator
import re
import textwrap
from .value_grades import equal

NUMBERS = dict(
    zip("zero one two three four five six seven eight nine ten".split(), range(11))
)
VALUES = {
    "null": None,
    "none": None,
    "true": True,
    "false": False,
    "empty string": "",
    "empty text": "",
    "blank text": "",
    **NUMBERS,
}
OPS = {
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.LtE: operator.le,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}
SCALARS = (int, str, bool, type(None))


def literal(text):
    term = text.strip().strip(chr(96)).strip()
    low = re.sub(r"^(?:an?|the) ", "", term.casefold())
    if low in VALUES:
        return VALUES[low]
    if re.fullmatch(r"(?:-?\d{1,9}|'[\w -]{0,40}'|\"[\w -]{0,40}\")", term):
        return ast.literal_eval(term)
    raise ValueError


def expr(node, x, name):
    if isinstance(node, ast.Name) and node.id == name:
        return x
    if isinstance(node, ast.Constant) and type(node.value) in SCALARS:
        return node.value
    if isinstance(node, ast.UnaryOp):
        value = expr(node.operand, x, name)
        if isinstance(node.op, ast.Not):
            return not value
        if isinstance(node.op, ast.USub) and type(value) is int:
            return -value
    if isinstance(node, ast.Compare):
        left = expr(node.left, x, name)
        for op, part in zip(node.ops, node.comparators):
            right = expr(part, x, name)
            if isinstance(op, (ast.Is, ast.IsNot)) and not isinstance(
                right, (type(None), bool)
            ):
                raise ValueError
            if not OPS[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        return expr(node.body if expr(node.test, x, name) else node.orelse, x, name)
    if isinstance(node, ast.BoolOp):
        for term in node.values:
            v = expr(term, x, name)
            if bool(v) == isinstance(node.op, ast.Or):
                return v
        return v
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult)
    ):
        a, b = expr(node.left, x, name), expr(node.right, x, name)
        if type(a) is int and type(b) is int and max(abs(a), abs(b)) < 10**10:
            return {
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
            }[type(node.op)](a, b)
    raise ValueError


def run(fn, x, param, visited=None):
    pending = list(fn.body)
    while pending:
        n = pending.pop(0)
        if visited is not None and isinstance(n, (ast.If, ast.Return)):
            visited.append(n.lineno)
        if isinstance(n, ast.If):
            pending[:0] = n.body if expr(n.test, x, param) else n.orelse
        elif isinstance(n, ast.Return):
            return expr(n.value, x, param) if n.value is not None else None
        elif isinstance(n, ast.Pass) or (
            isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
        ):
            continue
        else:
            raise ValueError
    return None


def inputs(q, fn, param):
    fn_name = re.escape(fn.name)
    q = q.strip().removesuffix("?").replace(chr(96), "")
    prefix = rf"(?:what (?:does|will) {fn_name} return|what is (?:the )?(?:result|output) of {fn_name})"
    direct = re.fullmatch(rf"what (?:does|will) {fn_name}\((.+)\) return", q, re.I)
    if direct:
        return [literal(direct[1])]
    match = re.fullmatch(prefix + r" (?:when|if|for|given|on) (.+)", q, re.I)
    if not match:
        raise ValueError
    parts = re.split(
        r"\s*(?:,\s*(?:and\s+)?|\band\b|\bversus\b|\bor\b)\s*", match[1], flags=re.I
    )
    if not 1 <= len(parts) <= 6:
        raise ValueError
    return [
        literal(
            re.sub(
                rf"^(?:(?:the )?(?:input|argument)|{re.escape(param)})\s*(?:is |equals |==? *)",
                "",
                v,
                flags=re.I,
            )
        )
        for v in parts
    ]


def parse_claims(body, requested):
    # Positional outputs require an explicit ordering cue for multiple cases.
    body = body.strip().removesuffix(".")
    ordered = bool(re.search(r",?\s+(respectively|in (?:that )?order)$", body, re.I))
    body = re.sub(r",?\s+(respectively|in (?:that )?order)$", "", body, flags=re.I)
    parts = re.split(
        r"\s*(?:;\s*|\.\s+|,\s*(?:and\s+)?|\band\b|\bwhile\b|\bwhereas\b)\s*",
        body,
        flags=re.I,
    )
    if len(parts) > len(requested):
        raise ValueError
    claims = {}
    for i, item in enumerate(parts):
        marker = r"(?:returns?|gives?|becomes?|outputs?|produces?|yields?|maps? to|results? in|->|→)"
        item = re.sub(
            r"^(?:(?:it|this|the function|the call) )?(?:returns?|produces?|yields?|outputs?|gives?(?: back)?|evaluates? to|you get|the result is|the output is)\s+",
            "",
            item,
            flags=re.I,
        )
        back = re.fullmatch(r"(.+?) (?:for|when given|on) (.+)", item, re.I)
        forward = re.fullmatch(
            rf"(?:for )?(.+?)\s*(?:\s+{marker}\s+|:\s*)(.+)", item, re.I
        )
        if back:
            key, value = literal(back[2]), literal(back[1])
        elif forward:
            key, value = literal(forward[1]), literal(forward[2])
        elif len(requested) == 1 or ordered:
            key, value = requested[i], literal(item)
        else:
            raise ValueError
        matches = [j for j, x in enumerate(requested) if equal(key, x)]
        if len(matches) != 1 or matches[0] in claims:
            raise ValueError
        claims[matches[0]] = value
    return claims


def check_contract(a):
    question, answer = a.get("question", ""), a.get("answer", "")
    selection = a.get("selection", {})
    refs = selection.get("ranges", [])
    if (
        not refs
        or refs[0].get("kind") != "root"
        or any(uid == refs[0].get("uid") for uid, _ in selection.get("skipped", []))
        or selection.get("ambiguous")
        or len(question) > 350
        or len(answer) > 450
    ):
        return None
    source = refs[0]["ref"].get("quote", "")
    if len(source) > 6000 or not source.strip() or not question or not answer.strip():
        return None
    try:
        root = ast.parse(textwrap.dedent(source))
        if len(root.body) != 1:
            return None
        fn = root.body[0]
        if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
            return None
        if (
            not refs[0]
            .get("uid", "")
            .endswith(f":{fn.name}@{refs[0]['ref'].get('start_line')}")
        ):
            return None
        if not re.search(r"(?<!\w)" + re.escape(fn.name) + r"(?!\w)", question):
            return None
        args = fn.args
        names = [n.arg for n in args.posonlyargs + args.args]
        if (
            len(names) != 1
            or args.vararg
            or args.kwarg
            or args.kwonlyargs
            or names[0] in ("self", "cls")
        ):
            return None
        if any(
            isinstance(
                n, (ast.Yield, ast.YieldFrom, ast.NamedExpr, ast.Global, ast.Nonlocal)
            )
            for n in ast.walk(fn)
        ):
            return None
        xs = inputs(question, fn, names[0])
        paths = [[] for _ in xs]
        expected = [run(fn, x, names[0], steps) for x, steps in zip(xs, paths)]
        claims = parse_claims(answer, xs)
        if not claims:
            return None
        conflict = any(not equal(expected[i], v) for i, v in claims.items())
        grade = (
            "incorrect"
            if conflict
            else ("correct" if len(claims) == len(xs) else "partially_correct")
        )
        return dict(
            label=grade,
            inputs=xs,
            expected=expected,
            paths=paths,
            observed=[dict(index=i, value=v) for i, v in sorted(claims.items())],
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        SyntaxError,
        OverflowError,
        RecursionError,
    ):
        return None
