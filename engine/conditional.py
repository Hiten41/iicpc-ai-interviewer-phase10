"""Prove the no-write return path of a bounded Java packed-field update."""

import re
from .bundle import build
from .judge import Finding
from .structure import parser, raw


def children(node):
    return [c for c in node.named_children if "comment" not in c.type]


def boolean_return(stmt):
    if stmt.type != "return_statement":
        return None
    values = children(stmt)
    if len(values) == 1 and values[0].type in {"true", "false"}:
        return raw(values[0])
    return None


def strip_parens(node):
    while node is not None and node.type == "parenthesized_expression":
        nested = children(node)
        if len(nested) != 1:
            return None
        node = nested[0]
    return node


def masked_no_write(fn):
    # Parse the method as a class member. Only straight-line pure local integer
    # declarations may precede the guard. Reject hidden calls and writes.
    source = "class Witness {\n" + "\n".join(fn.lines) + "\n}"
    tree = parser("java").parse(source.encode()).root_node
    if tree.has_error:
        return None
    (cls,) = children(tree)
    methods = children(cls.child_by_field_name("body"))
    if len(methods) != 1 or methods[0].type != "method_declaration":
        return None
    method = methods[0]
    if raw(method.child_by_field_name("type")) != "boolean":
        return None
    statements = children(method.child_by_field_name("body"))
    if len(statements) < 3:
        return None
    declarations, branch, fallback = statements[:-2], statements[-2], statements[-1]
    value = boolean_return(fallback)
    if value is None or branch.type != "if_statement" or branch.child_by_field_name("alternative"):
        return None
    local = {}
    for stmt in declarations:
        if stmt.type != "local_variable_declaration":
            return None
        for decl in children(stmt):
            if decl.type == "integral_type":
                continue
            if decl.type != "variable_declarator":
                return None
            expr = strip_parens(decl.child_by_field_name("value"))
            if expr is None or not re.fullmatch(r"(?:\w+|\w+\s*<<\s*\w+)", raw(expr)):
                return None
            local[raw(decl.child_by_field_name("name"))] = raw(expr)
    cond = strip_parens(branch.child_by_field_name("condition"))
    if (
        cond is None
        or cond.type != "binary_expression"
        or raw(cond.child_by_field_name("operator")) != "!="
    ):
        return None
    lhs = strip_parens(cond.child_by_field_name("left"))
    rhs = cond.child_by_field_name("right")
    if (
        lhs is None
        or lhs.type != "binary_expression"
        or raw(lhs.child_by_field_name("operator")) != "&"
    ):
        return None
    field = raw(lhs.child_by_field_name("left"))
    mask = raw(lhs.child_by_field_name("right"))
    if not re.fullmatch(r"\w+\[\w+\]", field) or mask != raw(rhs):
        return None
    bits = re.fullmatch(r"(0[xX][0-9a-fA-F]+|[1-9]\d*)[lL]?\s*<<\s*(\w+)", local.get(mask, ""))
    if not bits:
        return None
    limit = int(bits[1], 0)
    if limit < 1 or limit & (limit + 1):
        return None
    body = branch.child_by_field_name("consequence")
    # The full field makes the guard false. An arbitrary statement inside the
    # skipped branch cannot change the return value or write this field.
    # Inspect that branch only for the stronger claim about what its flag means.
    changed = None
    steps = children(body) if body.type == "block" else []
    if len(steps) == 2 and re.fullmatch(
        re.escape(field) + r"\s*\+=\s*\(?\s*1[lL]?\s*<<\s*" + re.escape(bits[2]) + r"\s*\)?\s*;",
        raw(steps[0]),
    ):
        changed = boolean_return(steps[-1])
    return limit, value, changed


NUM = {"one": 1, "three": 3, "seven": 7, "fifteen": 15, "thirty-one": 31, "sixty-three": 63}
NUMBER = r"(?:\d+|" + "|".join(NUM) + ")"
TARGET = r"(?:counter|field|nibble)"
PREFIX = (
    r"(?:(?:a|the|its|that|this)\s+)?(?:(?:saturated|full|packed|\d+-bit|four-bit|three-bit)\s+)?"
)
STABLE = (
    PREFIX
    + TARGET
    + r"\s+(?:(?:stays|remains) (?:unchanged|at ("
    + NUMBER
    + r"))|(?:does not change|receives no increment|is unchanged|is left unchanged))"
)
FLAG = r"(?:(?:the (?:method|function)|it) )?(?:returns?|yields?) (true|false)"
SIGNAL = r"(?:signals|reports|indicates) (?:that )?(?:nothing changed|no change)"
WRAP = r"(?:(?:it|the (?:counter|field|nibble)) )?(?:wraps(?: around)?(?: to (?:zero|0))?|rolls over)(?: and carries into the (?:adjacent|next) (?:counter|field))?"


def number(word):
    return int(word) if word.isdigit() else NUM[word]


def check(question, atom, refs):
    if not re.search(r"\b(?:counter|nibble|field)\b", question, re.I):
        return None
    q = question.lower()
    at = re.search(r"\b(?:already (?:holding|at)|holds|is at|equals)\s+(" + NUMBER + r")\b", q)
    full = re.search(r"\b(?:saturated|already full|all bits set|at (?:its |the )?maximum)\b", q)
    if not (at or full) or re.search(r"\b(?:not|never|unless|below|above|before|after|or)\b", q):
        return None
    named = {
        (c.path, c.function.start): c
        for c in refs
        if c.function
        and c.path.endswith(".java")
        and re.search(r"\b" + re.escape(c.function.name) + r"\b", question)
    }
    if len(named) != 1:
        return None
    bundle = build(next(iter(named.values())))
    if not bundle.complete or bundle.truncated:
        return None
    outcome = masked_no_write(bundle.function)
    if not outcome:
        return None
    limit, value, changed = outcome
    if at and number(at[1]) != limit:
        return None
    parts = re.split(
        r"\s+and\s+(?=(?:signals|reports|indicates|returns|the (?:method|function) returns)\b)",
        atom.lower().strip().rstrip(".!"),
    )
    votes = []
    for part in parts:
        if m := re.fullmatch(STABLE, part):
            width = re.search(r"\b(\d+|three|four)-bit\b", part)
            if width and {"three": "3", "four": "4"}.get(width[1], width[1]) != str(
                limit.bit_length()
            ):
                return None
            if "nibble" in part and limit != 15:
                return None
            votes.append(m[1] is None or number(m[1]) == limit)
        elif m := re.fullmatch(FLAG, part):
            votes.append(m[1] == value)
        elif re.fullmatch(SIGNAL, part):
            # "signals no change" requires the conventional false flag as well as no write.
            if (value, changed) != ("false", "true"):
                return None
            votes.append(True)
        elif re.fullmatch(WRAP, part):
            votes.append(False)
        else:
            return None
    (c,) = bundle.ranges
    return Finding(
        "supported" if all(votes) else "contradicted",
        atom,
        c,
        f"With all selected bits set, the write is skipped and the method returns {value}.",
        "evaluated the guarded mutation and its fall-through return",
        bundle.ranges,
    )
