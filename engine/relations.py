"""Compare normalized candidate conditions over finite partitions. No host evaluation."""

import ast
import itertools
import re
from .predicate_paths import trace


def compile_relation(fn, args, q):
    if any(a.lower() != a or not a.isidentifier() for a in args):
        return
    nodes = list(ast.walk(fn))
    if any(
        isinstance(
            n,
            (
                ast.Call,
                ast.BinOp,
                ast.Attribute,
                ast.Subscript,
                ast.Try,
                ast.Raise,
                ast.For,
                ast.While,
                ast.Lambda,
            ),
        )
        for n in nodes
    ):
        return
    if any(isinstance(n, ast.Constant) and type(n.value) not in (str, bool, int) for n in nodes):
        return
    if len(args) == 2:
        if any(isinstance(n, ast.Compare) for n in nodes):
            return
        domain = list(itertools.product([False, True], repeat=2))
    else:
        constants = {n.value for n in nodes if isinstance(n, ast.Constant) and type(n.value) is int}
        constants |= {-n for n in constants}
        if len(constants) > 8:
            return
        domain = [
            (v,) for v in sorted({n + d for n in constants | {0} for d in (-1, -0.5, 0, 0.5, 1)})
        ]
    paths = [
        dict(params=dict(zip(args, x)), **trace(fn, params=dict(zip(args, x)))) for x in domain
    ]
    if any(
        p["status"] != "resolved" or p["exception"] or type(p["return"]) not in (bool, str)
        for p in paths
    ):
        return
    outputs = sorted({str(p["return"]).lower() for p in paths})
    if len(outputs) != 2 or not all(re.fullmatch(r"[a-z]\w{0,32}", v) for v in outputs):
        return
    if not any(re.search(r"\b" + o + r"\b", q) for o in outputs):
        return
    return dict(
        paths=paths,
        parameters=args,
        outputs=outputs,
        domain="boolean pair" if len(args) == 2 else "numeric",
    )


def normalize(text):
    text = text.strip(" ,.")
    for pattern, op in [
        (r"(?:is )?(?:greater than or equal to|at least|no less than)", ">="),
        (r"(?:is )?(?:less than or equal to|at most|no more than)", "<="),
        (r"(?:is )?(?:strictly )?(?:above|greater than|exceeds)", ">"),
        (r"(?:is )?(?:strictly )?(?:below|less than)", "<"),
        (r"(?:is )?(?:not equal to|differs from)", "!="),
        (r"(?:is )?(?:equal to|equals)", "=="),
    ]:
        text = re.sub(r"\b" + pattern + r"\b", op, text)
    text = re.sub(r" (?:is|are) (?:true|truthy)$", "", text)
    text = re.sub(r"^(?:both|either) ", "", text)
    match = re.fullmatch(r"neither (\w+) nor (\w+)", text)
    if match:
        text = f"not ({match[1]} or {match[2]})"
    return text


def relation(spec, a):
    """Emit individual supported or contradicted propositions. Unknown syntax abstains."""
    facts = spec["facts"]
    args = facts["parameters"]
    output = "(" + "|".join(facts["outputs"]) + ")"
    text = re.sub(r"^(?:as far as i can tell|for this function|in short|basically),?\s*", "", a)
    text = re.sub(r"\b(?:it |the function )?(?:returns?|yields?|gives?|produces?)\s+", "", text)
    text = re.sub(r" (?:is selected|is returned)\b", "", text)
    text = re.sub(r"[, .]+(?:and )?(?:in all other cases|else|otherwise) +", ", else ", text)
    text = re.sub(r"[, ]+and " + output + r" otherwise", r", else \1", text)
    text = text.split(". ")[0].rstrip(".")
    both = text.split(", else ")
    if len(both) > 2:
        return []
    main = both[0]
    m = re.fullmatch(output + r" (?:if|when|whenever|only if|iff) (.+)", main)
    if m:
        selected, statement = m.groups()
    else:
        m = re.fullmatch(
            r"(?:(?:when|if|whenever) )?(.+?)(?:\s*->\s*|,? (?:then )?)" + output, main
        )
        if not m:
            return []
        statement, selected = m.groups()
    condition = normalize(statement)
    try:
        expr = ast.parse(condition, mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return []
    nodes = list(ast.walk(expr))
    if len(nodes) > 40 or any(
        not isinstance(
            x,
            (
                ast.Name,
                ast.Constant,
                ast.UnaryOp,
                ast.USub,
                ast.Not,
                ast.BoolOp,
                ast.Compare,
                ast.cmpop,
                ast.And,
                ast.Or,
                ast.Load,
            ),
        )
        for x in nodes
    ):
        return []
    if any(isinstance(x, ast.Name) and x.id not in args for x in nodes):
        return []
    if any(isinstance(x, ast.Constant) and type(x.value) not in (int, bool) for x in nodes):
        return []
    if len(args) == 2 and any(isinstance(x, ast.Compare) for x in nodes):
        return []
    fn = ast.parse("def check():\n return False").body[0]
    fn.body[0].value = expr
    rows = []
    for path in spec["paths"]:
        val = trace(fn, params=path["params"])
        if val["status"] != "resolved" or val["exception"]:
            return []
        rows.append((bool(val["return"]), str(path["return"]).lower() == selected))
    if len({i for i, _ in rows}) < 2:
        return []
    exact = all(i == j for i, j in rows)
    matches = all(not i or j for i, j in rows)
    if "only if" in main:
        matches = all(i or not j for i, j in rows)
    verdict = exact if len(both) == 2 or "iff" in main else matches
    claims = [("condition", main, verdict, condition, selected)]
    if len(both) == 2:
        if both[1] not in facts["outputs"]:
            return []
        claims.append(
            ("other", both[1], both[1] != selected and exact, "not (" + condition + ")", both[1])
        )
    return claims
