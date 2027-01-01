"""Describe directly visible straight-line guard outcomes. One branch, one statement."""

import re
from functools import lru_cache

NAME = r"(?:this\.|self\.|s\.)?#?[A-Za-z_][\w.#]*"


def identifier(value):
    value = re.sub(r"\b(this|self)\.", "", value).replace("#", "")
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", value).replace("_", " ").strip()


def condition_text(expr):
    expr = expr.strip()
    if expr.startswith(("!", "not ")) and re.fullmatch(NAME, expr.lstrip("!").removeprefix("not ")):
        return identifier(expr.lstrip("!").removeprefix("not ")) + " is absent or false"
    for op, word in [
        ("!==", "differs from"),
        ("!=", "differs from"),
        (">=", "is at least"),
        ("<=", "is at most"),
        ("===", "equals"),
        ("==", "equals"),
        (">", "exceeds"),
        ("<", "is below"),
    ]:
        if op in expr:
            a, b = expr.split(op, 1)
            return identifier(a) + " " + word + " " + identifier(b)
    return identifier(expr)


def describe(line):
    line = line.strip().rstrip(";")
    if line.startswith(("//", "#", "/*", "*")):
        return None
    for term, explanation in [
        ("return false", "returns false"),
        ("return true", "returns true"),
        ("break", "stops the loop"),
        ("continue", "skips this iteration"),
        ("return", "returns without a value"),
    ]:
        if line == term:
            return explanation
    m = re.fullmatch(r"(?:throw(?: new)?|raise)\s+([\w.]+).*", line)
    if m:
        return "raises " + identifier(m[1]) + " and rejects this case"
    m = re.fullmatch("(" + NAME + r")\s*=\s*(undefined|null|nil|None)", line)
    if m:
        return "clears " + identifier(m[1]) + " so its reference is no longer retained"
    m = re.fullmatch(r"return\s+(.{1,75})", line)
    if m:
        return "returns " + identifier(m[1])
    m = re.fullmatch(r"(return|yield)\s+(.{1,75})", line)
    if m:
        return m[1] + "s " + identifier(m[2])
    m = re.fullmatch(
        "(" + NAME + r")\.(delete|remove|clear|push|append|add)\(([^()\n]{0,50})\)", line
    )
    if m:
        return (
            {
                "delete": "deletes",
                "remove": "removes",
                "clear": "clears",
                "push": "appends",
                "append": "appends",
                "add": "adds",
            }[m[2]]
            + " "
            + identifier(m[3])
            + " in "
            + identifier(m[1])
        )
    m = re.fullmatch(r"(resolve|reject)\(([^()\n]{0,50})\)", line)
    if m:
        return (
            "fulfills the promise with " if m[1] == "resolve" else "rejects the promise with "
        ) + (identifier(m[2]) or "undefined")
    return None


@lru_cache(maxsize=4096)
def guard_facts(text):
    lines = text.splitlines()
    facts = []
    for i, line in enumerate(lines[:-1]):
        line = line.strip()
        match = re.fullmatch(r"(?:}\s*)?(?:else\s+)?if\s*\((.{1,105})\)\s*{", line) or re.fullmatch(
            r"if\s+(.{1,105}?)(?:\s*\{|:)", line
        )
        if not match or "//" in match[1] or "#" in match[1] and "this.#" not in match[1]:
            continue
        outcome = describe(lines[i + 1])
        if outcome:
            facts.append(
                "When " + condition_text(match[1]) + ", the implementation " + outcome + "."
            )
    return tuple(dict.fromkeys(facts))
