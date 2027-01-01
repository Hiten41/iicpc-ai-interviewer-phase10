"""Corroborate an explicitly ordered fallback description for a mapped callee."""

import ast, re
from .selective8 import scope
from .behavior import bind


def returned_value(stmt):
    if not isinstance(stmt, ast.Return):
        return None
    v = stmt.value
    if isinstance(v, ast.Call) and ast.unparse(v.func).endswith(".cast") and len(v.args) == 2:
        v = v.args[1]
    return ast.unparse(v) if v else "None"


def ordered_fallback(m, answer):
    if len(m["links"]) != 1:
        return None
    target = m["links"][0]["callee"]
    named = {
        f.name: f
        for ref in m["extension"]
        if ref["quote"].lstrip().startswith("def ") and (f := scope(ref))
    }
    if target not in named or not named[target].body:
        return None
    first = named[target].body[0]
    if not isinstance(first, ast.Assign) or not isinstance(first.value, ast.Call):
        return None
    call = first.value
    helper = named.get(ast.unparse(call.func))
    if not helper or len(helper.body) != 4:
        return None
    binding = bind(helper, call)
    if not binding:
        return None
    branch, load, retry, fail = helper.body
    if not (
        isinstance(branch, ast.If)
        and isinstance(retry, ast.If)
        and isinstance(load, ast.Assign)
        and len(branch.body) == len(retry.body) == len(load.targets) == 1
        and not branch.orelse
        and not retry.orelse
        and isinstance(load.targets[0], ast.Name)
        and returned_value(fail) == "None"
    ):
        return None
    formal = returned_value(branch.body[0])
    attr = load.value
    if formal not in binding or not (
        isinstance(attr, ast.Call)
        and ast.unparse(attr.func) == "getattr"
        and len(attr.args) == 3
        and ast.unparse(attr.args[0]) == formal
        and isinstance(attr.args[1], ast.Constant)
        and type(attr.args[1].value) == str
        and isinstance(attr.args[2], ast.Constant)
        and attr.args[2].value is None
    ):
        return None
    field = attr.args[1].value
    name = load.targets[0].id
    if returned_value(retry.body[0]) != name:
        return None
    if (
        not isinstance(branch.test, ast.Call)
        or not branch.test.args
        or ast.unparse(branch.test.args[0]) != formal
    ):
        return None
    checks = [
        n
        for n in ast.walk(retry.test)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) == ast.unparse(branch.test.func)
        and n.args
        and ast.unparse(n.args[0]) == name
    ]
    if len(checks) != 1:
        return None
    actual = binding[formal]
    # Transfer ordered argument roles. A model must still attest the whole explanation.
    if not re.search(r"\b" + re.escape(target) + r"\b", answer):
        return None
    if re.search(
        r"\b(?:not|never|only|first tries the alternative|reversed|also|before trying)\b",
        answer,
        re.I,
    ):
        return None
    if not re.search(
        r"(?<!\w)"
        + re.escape(actual)
        + r"\b[^.!?]{0,55}\b(?:then|next|followed by|falls back to|before)\b[^.!?]{0,32}\b"
        + re.escape(field)
        + r"\b",
        answer,
        re.I,
    ):
        return None
    return dict(
        dispatch=target,
        call=helper.name,
        binding=binding,
        first=actual,
        second=field,
        predicate=ast.unparse(branch.test.func),
        lines=[branch.lineno, load.lineno, retry.lineno, fail.lineno],
        status="explicit argument and fallback order only, conditional on mapped callee",
    )
