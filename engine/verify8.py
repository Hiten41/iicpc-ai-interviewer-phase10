"""Select facts for a specific assertion. Unknown is never a negative vote."""

import ast, re
from .selective8 import (
    scope,
    simple_replacement,
    type_conversions,
    roles,
    atoms,
    numeric_claim,
    conversion_claim,
    UNCERTAIN,
)
from .paths8 import graph


def safe_import(files, ref, mod):
    tree = ast.parse(files[ref["path"]])
    assigned = [
        x
        for x in tree.body
        if isinstance(x, ast.Import)
        for a in x.names
        if a.name == mod and a.asname in (None, mod)
    ]
    if len(assigned) != 1 or any(p.split("/")[-1] == mod + ".py" for p in files):
        return False
    for n in ast.walk(tree):
        if (isinstance(n, ast.Name) and n.id == mod and isinstance(n.ctx, ast.Store)) or (
            isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == mod
        ):
            return False
        if isinstance(n, ast.alias) and (n.asname == mod and n.name != mod or n.name == "*"):
            return False
        if (
            isinstance(n, ast.Attribute)
            and isinstance(n.ctx, ast.Store)
            and ast.unparse(n.value) == mod
        ):
            return False
    return True


def verify(material, files, index, q, answer):
    raw = atoms(answer)
    claims = [
        dict(text=t, state="UNKNOWN", witnesses=[], reason="no exact relation with matching scope")
        for t in raw
    ]
    result = dict(
        claims=claims,
        facts=[],
        paths=[],
        issues=[],
        conflicts=[],
        supported=[],
        typed=[],
        controlled=False,
    )
    if not material.get("eligible"):
        result["issues"].append("no verified Python scope")
        return result
    ref = material["primary"][0]
    name = material["symbol"]
    fn = scope(ref)
    result["paths"] = graph(material, files, index)
    if (
        not fn
        or len(index.get(name, [])) != 1
        or not re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", q)
        or fn.name != name
        or (
            ref["start_line"] > 1
            and files[ref["path"]].splitlines()[ref["start_line"] - 2].lstrip().startswith("@")
        )
    ):
        result["issues"].append("implicit, ambiguous or decorated scope cannot authorize a veto")
        return result
    if any(
        isinstance(n, (ast.Lambda, ast.Yield, ast.YieldFrom, ast.Await, ast.Global, ast.Nonlocal))
        for n in ast.walk(fn)
    ):
        result["issues"].append("suspended or nonlocal effects")
        return result
    replacement = simple_replacement(ref, fn)
    typed = type_conversions(ref, fn)
    if typed:
        if any(
            isinstance(n, ast.Name)
            and isinstance(n.ctx, ast.Store)
            and n.id in ("bytes", "str", "isinstance")
            for n in ast.walk(ast.parse(files[ref["path"]]))
        ):
            typed = []
    if replacement:
        result["facts"].append(replacement)
    result["facts"] += typed
    result["typed"] = [x["input"] for x in typed]
    numeric = (
        "math." in ref["quote"]
        and "math" not in [a.arg for a in fn.args.args]
        and safe_import(files, ref, "math")
    )
    result["controlled"] = True
    for i, c in enumerate(claims):
        t = c["text"]
        if UNCERTAIN.search(t):
            continue
        witness = []
        state = "UNKNOWN"
        assertion = None
        if replacement:
            role = roles(t, replacement["old"], replacement["new"])
            if role:
                assertion = role
                witness = [replacement]
                state = "SUPPORTED" if role["forward"] != role["negated"] else "CONTRADICTED"
        if typed:
            prop = conversion_claim(t)
            if prop:
                item = next((e for e in typed if e["input"] == prop["subject"]), None)
                if item:
                    assertion = prop
                    witness = [item]
                    state = (
                        "SUPPORTED"
                        if (item["operation"] == prop["operation"]) != prop["negated"]
                        else "CONTRADICTED"
                    )
        if numeric:
            numeric_result = numeric_claim(ref, fn, t)
            if numeric_result:
                assertion, witness, state = numeric_result
                result["facts"].extend(witness)
        if not assertion:
            # Possible handlers, unresolved lookups and other scopes cannot trigger a veto.
            mentions = re.findall(r"\b[A-Z]\w*(?:Error|Exception)\b", t)
            if mentions:
                c["possible_origins"] = [
                    s for s in result["paths"] if s.get("exception") in mentions
                ]
                c["reason"] = "exception name alone cannot prove call path, guard or propagation"
            continue
        c.update(
            assertion=assertion,
            state=state,
            witnesses=witness,
            reason="explicit roles and a matching source operation or a concrete path witness",
        )
        if state == "CONTRADICTED":
            c["addition"] = i > 0 and (
                assertion["operation"] == "equivalent output"
                or bool(re.search(r"\b(?:also|additionally|furthermore)\b", t, re.I))
            )
            result["conflicts"].append(i)
        else:
            result["supported"].append(i)
    return result


def certificate_mini(result, material, q, answer):
    """A single pure transformation with an explicit invariant, no novel claims."""
    claims = result["claims"]
    if result["conflicts"] or not result["controlled"] or len(result["facts"]) != 1:
        return False
    op = result["facts"][0]
    if op["kind"] != "substitute" or len(claims) != 2 or result["supported"] != [0]:
        return False
    if re.search(r"\b(why|exception|memory|runtime|time|speed|performance|complexity)\b", q, re.I):
        return False
    literal = claims[-1]["text"].lower().strip(" .")
    invariant = re.fullmatch(
        r"(?:all )?(?:the )?(?:surrounding text|other characters|rest|everything else) (?:survives? verbatim|(?:stays?|remains?|is|are) (?:unchanged|intact|the same))",
        literal,
    )
    return bool(invariant and not claims[0]["assertion"]["negated"])
