"""High-precision local facts about returned values. Unknown calls have no reduction semantics."""

import re
from dataclasses import dataclass
from .evidence import words, clean
from .flow import IDENT
from .bundle import build, choose
from .judge import Finding, PROPOSAL
from .predicates import condition_text, describe

FAMILY = {"minimum", "maximum", "sum", "average", "product", "count"}
OPS = {
    "minimum": r"smallest|minimum|min\b|least|lowest|lesser",
    "maximum": r"largest|maximum|max\b|greatest|highest|greater of",
    "sum": r"sums?|summing|summation|adds?(?: them| the values| all)? together|totals?",
    "average": r"averages?|averaging|arithmetic mean|mean",
    "product": r"products?|multipl(?:y|ies|ied|ication)",
    "sort": r"sort(?:s|ed|ing)?|ascending order",
    "reverse": r"revers(?:e|es|ed|ing)",
    "count": r"number of (?:elements|entries|items)|counts? (?:the )?(?:elements|items)",
    "mask": r"extracts? (?:the )?(?:four |packed )?counters?|nibbles?|four.bit|low(?:est)? bits?|bitwise and|masks?",
    "shift": r"right.shift|shifts? (?:it |bits? )?(?:to the )?right",
    "filter": r"filters?|filtering",
    "lookup": r"looks? up|lookup|by (?:its |the )?key",
}
NAME = r"[A-Za-z_$][\w$]*"


@dataclass(frozen=True)
class Fact:
    kind: str
    operation: str
    target: str
    expression: str
    start: int
    end: int
    description: str
    returned: bool = False
    status: str = "syntactic"
    operands: tuple = ()
    conditions: tuple = ()


def direct(expr, fn, path):
    text = expr.strip().rstrip(";")
    python = path.endswith(".py")
    average = re.fullmatch(r"sum\((\w+)\)\s*/\s*len\(\1\)", text)
    if (
        average
        and python
        and not ({"sum", "len"} & (fn.shadowed | set(IDENT.findall(fn.signature))))
    ):
        return "average"
    if python and re.fullmatch(r"\[(\w+) for \1 in \w+ if [^\[\]]+\]", text):
        return "filter"
    if (
        re.fullmatch(r"(?:list\()?sorted\([^()]*\)\)?", text)
        and python
        and "sorted" not in fn.shadowed | set(IDENT.findall(fn.signature))
        and "," not in text
    ):
        return "sort"
    if (
        re.fullmatch(r"(?:list\()?reversed\([^()]*\)\)?", text)
        and python
        and "reversed" not in fn.shadowed | set(IDENT.findall(fn.signature))
    ):
        return "reverse"
    if re.fullmatch(r"[\w.]+\[(?:0|-1)\]", text):
        return "selection"
    if re.fullmatch(r"[\w.]+(?:\[[\w.]+\]|\.get\([\w.]+\))", text):
        return "lookup"
    m = re.fullmatch(
        r"(?:(Math\.|java\.lang\.Math\.|std::))?(min|max|sum|len|prod)\(([^()]+)\)", text, re.S
    )
    if not m:
        return None
    ns, name, args = m.groups()
    if (
        ns is None
        and (not python or name in fn.shadowed or re.search(r"\b" + name + r"\b", fn.signature))
    ) or (ns and ns.rstrip(".:") in (fn.shadowed | set(IDENT.findall(fn.signature)))):
        return None
    if ns == "std::" and not path.endswith((".cpp", ".hpp", ".cc", ".cxx", ".h")):
        return None
    if ns == "Math." and not path.endswith((".java", ".js", ".ts", ".tsx", ".jsx")):
        return None
    if ns and name not in {"min", "max"}:
        return None
    if ns is None and name == "prod":
        return None
    if not re.fullmatch(r"[\w.\[\]-]+(?:\s*,\s*[\w.\[\]-]+)*", args):
        return None
    if name in {"sum", "len"} and "," in args:
        return None
    return {"min": "minimum", "max": "maximum", "sum": "sum", "len": "count", "prod": "product"}[
        name
    ]


def facts(bundle):
    fn = bundle.function
    if not fn or not bundle.complete:
        return ()
    dep = fn.dependencies
    out = []

    def add(s, op, description, returned=False, target=None):
        expr = s.expr or s.text
        operands = tuple(dict.fromkeys(IDENT.findall(expr)))
        out.append(
            Fact(
                s.kind,
                op,
                target or s.target,
                expr,
                s.start,
                s.end,
                description,
                returned,
                "local inference" if returned else "syntactic",
                operands,
                tuple(fn.steps[i].expr for i in s.controls),
            )
        )

    for s in dep:
        if s.kind in {"guard", "loop"}:
            add(s, s.kind, "The " + s.kind + " condition is " + s.text)
        if s.kind in {
            "return_statement",
            "break_statement",
            "throw_statement",
            "raise_statement",
            "continue_statement",
        }:
            guards = [fn.steps[i].text for i in s.controls]
            add(
                s,
                s.kind,
                "Under " + ", ".join(guards) + ", executes " + s.text
                if guards
                else "Executes " + s.text,
            )
        if s.kind in {"return_statement", "break_statement", "continue_statement"} and s.controls:
            guard = fn.steps[s.controls[-1]]
            action = describe(s.text) or ("returns " + s.expr if s.expr else None)
            if action and guard.kind == "guard":
                add(
                    s,
                    "branch",
                    "When "
                    + condition_text(guard.expr.strip(" ()"))
                    + ", the function "
                    + action
                    + ".",
                )
        if s.kind in {"definition", "return_statement"}:
            expr = s.expr
            if re.search(r"\s&\s*(?:0x[\da-fA-F]+|\d+)[lLuU]*\b", expr):
                add(s, "mask", "Applies the bitwise mask in " + expr)
            if ">>" in expr:
                add(s, "shift", "Shifts right in " + expr)
            if re.search(r"\+\+|\+=\s*1\b", s.text):
                add(s, "increment", "Increments " + s.target)
            if re.search(r"--|-=\s*1\b", s.text):
                add(s, "decrement", "Decrements " + s.target)
        if s.kind == "effect":
            m = re.fullmatch(
                r"([\w.]+)\.(append|push|add|popleft|pop|remove|delete|put)\((.*)\)", s.text
            )
            if m:
                add(s, "call", "Calls " + m[2] + " on " + m[1])
    returns = [s for s in fn.steps if s.kind == "return_statement"]
    if not returns:
        return tuple(out)
    # One ordinary result path may coexist with an early empty/uninitialized sentinel.
    ordinary = [
        s
        for s in returns
        if s.expr.strip() not in {"", "None", "null", "undefined", "0", "-1", "false"}
    ]
    if len(ordinary) != 1:
        return tuple(out)
    ret = ordinary[0]
    expr = ret.expr.strip()
    op = direct(expr, fn, bundle.origin.path)
    witness = ret
    ratio = re.fullmatch(r"(" + NAME + r")\s*/\s*(?:len\(\w+\)|[\w.]+\.length(?:\(\))?)", expr)
    name = ratio[1] if ratio else expr
    defs = [
        s for s in fn.steps if s.kind == "definition" and s.target == name and s.start <= ret.start
    ]
    if not op and IDENT.fullmatch(name) and defs:
        last = defs[-1]
        rhs = last.expr
        update = last.text
        candidate = direct(rhs, fn, bundle.origin.path)
        loops = [fn.steps[i] for i in last.controls if fn.steps[i].kind == "loop"]
        guards = [fn.steps[i] for i in last.controls if fn.steps[i].kind == "guard"]
        bound = len(defs) == 2 and len(loops) == 1 and not defs[0].controls
        init = defs[0].expr.strip() if bound else ""
        if any(s.kind in {"break_statement", "continue_statement"} for s in fn.steps) or any(
            re.search(r"\belse\b", g.text) for g in guards
        ):
            return tuple(out)
        if len(defs) == 1 and not last.controls:
            op = candidate
        elif bound:
            args = re.fullmatch(r"[\w.:]+\(\s*(" + NAME + r")\s*,\s*([^,)]+)\)", rhs)
            if (
                candidate in {"minimum", "maximum"}
                and args
                and name in {args[1], args[2].strip()}
                and not guards
            ):
                op = candidate
            if (
                not guards
                and init in {"0", "0.0"}
                and (
                    re.fullmatch(re.escape(name) + r"\s*\+=\s*[\w.\[\]]+", update)
                    or re.fullmatch(re.escape(name) + r"\s*\+\s*[\w.\[\]]+", rhs)
                )
            ):
                op = "count" if re.search(r"(?:\+=|\+)\s*1$", update) else "sum"
            if (
                not guards
                and init in {"1", "1.0"}
                and (
                    re.fullmatch(re.escape(name) + r"\s*\*=\s*[\w.\[\]]+", update)
                    or re.fullmatch(re.escape(name) + r"\s*\*\s*[\w.\[\]]+", rhs)
                )
            ):
                op = "product"
            if len(guards) == 1:
                condition = guards[0].expr.strip(" ()")
                for cmp, reverse, operation in [("<", ">", "minimum"), (">", "<", "maximum")]:
                    if re.fullmatch(
                        re.escape(rhs) + r"\s*" + cmp + r"=?\s*" + re.escape(name), condition
                    ) or re.fullmatch(
                        re.escape(name) + r"\s*" + reverse + r"=?\s*" + re.escape(rhs), condition
                    ):
                        op = operation
            # A biased initializer can clip every input. Recognize neutral or input-derived seeds.
            if op in {"minimum", "maximum"}:
                neutral = bool(
                    re.fullmatch(
                        r"(?:Integer|Long|Number)\.(?:MAX_VALUE|POSITIVE_INFINITY)"
                        if op == "minimum"
                        else r"(?:(?:Integer|Long)\.MIN_VALUE|Number\.NEGATIVE_INFINITY)",
                        init,
                    )
                ) or bool(re.fullmatch(r"[\w.]+\[0\]", init))
                if not neutral:
                    op = None
        witness = last
        if ratio:
            denom = re.search(r"(?:len\((\w+)\)|(\w+)\.length)", expr)
            collection = next((v for v in denom.groups() if v), "") if denom else ""
            linked = any(
                re.search(r"\b(?:in|of)\s+" + re.escape(collection) + r"\b", s.text) for s in loops
            )
            op = "average" if op == "sum" and linked else None
    if op:
        explanations = {
            "minimum": "smallest value",
            "maximum": "largest value",
            "sum": "sum of the accumulated values",
            "count": "number of input elements",
            "average": "arithmetic mean of the inputs",
            "product": "product of the accumulated values",
            "sort": "values in ascending order",
            "filter": "elements satisfying the comprehension condition",
            "lookup": "value at the selected key",
            "reverse": "values in reverse order",
            "selection": "element at the specified index",
        }
        add(
            witness,
            op,
            "On the result path the function returns the " + explanations[op] + ".",
            True,
            name,
        )
    return tuple(out)


def operations(atom):
    return {op for op, pat in OPS.items() if re.search(r"\b(?:" + pat + r")\b", atom, re.I)}


def compatible_claim(question, atom, refs):
    """Return a conclusive or guarded finding for an explicit operation, else defer to the judge."""
    if PROPOSAL.search(atom) or not clean(atom):
        return None
    parts = re.split(r"\b(?:rather than|instead of)\b", atom, maxsplit=1, flags=re.I)
    ops = operations(parts[0])
    excluded = operations(parts[1]) if len(parts) > 1 else set()
    if re.search(r"divides? the sum by the number of (?:elements|items)", parts[0], re.I):
        ops = (ops - {"sum", "count"}) | {"average"}
    if not ops:
        return None
    if re.search(
        r"\b(?:why|when|under what|side effects?|exception|complexity)\b", question, re.I
    ) and not re.search(r"\b(?:if|when|because|unless|under|while)\b", atom, re.I):
        return Finding(
            "insufficient",
            atom,
            raw="operation alone cannot establish the requested condition or rationale",
        )
    primary = choose(refs, question)
    if not primary:
        return Finding("insufficient", atom, raw="operation lacks a source function")
    bundle = build(primary[0])
    fs = facts(bundle)
    if not fs:
        return Finding("insufficient", atom, raw="operation lacks a complete local witness")
    inspected = bundle.ranges
    helper = getattr(primary[0], "callee", None)
    if helper and helper.function and not any(f.returned for f in fs):
        returned = [s for s in bundle.function.steps if s.kind == "return_statement"]
        parameters = re.search(r"\(([^()]*)\)", bundle.function.signature)
        passed = (
            re.fullmatch(re.escape(helper.symbol) + r"\(\s*([\w, ]+)\)", returned[0].expr)
            if len(returned) == 1
            else None
        )
        if (
            passed
            and parameters
            and not returned[0].controls
            and passed[1].replace(" ", "") == parameters[1].replace(" ", "")
        ):
            hb = build(helper)
            if hb.complete:
                bundle = hb
                fs = facts(hb)
                inspected += hb.ranges
    ret = next((f for f in fs if f.returned), None)
    aggregate = ops & FAMILY
    if (
        aggregate
        and re.search(r"\b(?:when|if|exception|side effect)\b", question, re.I)
        and not re.search(
            r"\b(?:return|value|compute|aggregate|result|estimate)\w*\b", question, re.I
        )
    ):
        return Finding(
            "insufficient", atom, raw="returned aggregate does not establish requested condition"
        )
    if aggregate and not ret:
        return Finding("insufficient", atom, raw="unresolved returned operation")
    expected = ret.operation if ret else None
    if aggregate and expected not in FAMILY:
        return Finding("insufficient", atom, raw="returned operation is outside this comparison")
    neg = bool(re.search(r"\b(?:not|never|doesn't|doesn’t)\b", parts[0], re.I))
    conflict = (
        bool(aggregate and (aggregate != {expected} if not neg else expected in aggregate))
        or expected in excluded
    )
    if neg and not conflict:
        return Finding("insufficient", atom, raw="negation does not identify the result")
    semantic = ops - aggregate
    found = {f.operation for f in fs}
    if not conflict and not semantic <= found:
        return Finding("insufficient", atom, raw="additional operation lacks a source witness")
    if not conflict and not aggregate and not semantic:
        return None
    # Require material qualifiers too. Overlap can reject an unbound claim, never prove it.
    if (
        re.search(r"\b(?:always|unconditionally)\b", atom, re.I)
        and sum(f.kind == "return_statement" for f in fs) > 1
    ):
        return Finding("insufficient", atom, raw="multiple return paths")
    if excluded and not excluded <= FAMILY:
        return Finding("insufficient", atom, raw="unverified excluded operation")
    if len(parts) > 1 and not excluded:
        return Finding("insufficient", atom, raw="unverified comparison")
    if not conflict:
        ok = qualifiers(parts[0], question, bundle, fs)
        if not ok:
            return Finding("insufficient", atom, raw="unverified qualifier or operand")
    proof = ret if aggregate else next((f for f in fs if f.operation in semantic), None)
    if not proof:
        return None
    if not aggregate and neg:
        conflict = True
    chunk = next((c for c in bundle.ranges if c.start <= proof.start <= c.end), None)
    if not chunk:
        return Finding("insufficient", atom, raw="decisive line omitted")
    return Finding(
        "contradicted" if conflict else "supported",
        atom,
        chunk,
        proof.description,
        "local return/control dataflow: " + proof.operation,
        inspected,
    )


def qualifiers(atom, question, bundle, fs):
    fn = bundle.function
    code = " ".join(s.text for s in fn.dependencies)
    # Validate count and bit-width explicitly, even if the question mentions them.
    numbers = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8}
    for tok in re.findall(r"\b(?:two|three|four|five|six|eight|\d+)\b", atom.lower()):
        n = numbers.get(tok, int(tok) if tok.isdigit() else 0)
        if not any(
            re.search(
                r"\b\w+\s*=\s*0\s*;\s*(\w+)\s*<\s*" + str(n) + r"\s*;\s*(?:\1\+\+|\+\+\1)", s.text
            )
            or re.search(r"\brange\(" + str(n) + r"\)", s.text)
            for s in fn.steps
            if s.kind == "loop"
        ):
            return False
    if re.search("nibble|four.bit", atom, re.I) and not any(
        re.search(r"&\s*(?:0xf|15)[lLuU]*\b", f.expression, re.I) for f in fs
    ):
        return False
    if re.search(r"\b(?:ascending|descending)\b", atom, re.I) and not any(
        f.operation == "sort" and f.returned for f in fs
    ):
        return False
    if re.search(r"\bdescending\b", atom, re.I):
        return False
    if "hash" in atom.lower() and not re.search("hash", code, re.I):
        return False
    vocab = set(words(question + " " + fn.name + " " + code))
    grammar = "the a an it its of to in on for each all any those these their they them this that result results value values number returns return returning returned takes take computes compute selects chooses uses picks produces produces becomes gets gives forms holds finds estimates estimated readings observations observed inputs entries elements items collection answer are is be as by and into out from previous current running over together adds add adding outputs output smallest least minimum min lowest lesser largest greatest maximum max highest sums sum sums summation totals total average averages averaging mean arithmetic product multiply multiplies multiplying extracts extract extracted packed nibble nibbles bit bits low lowest mask masks counter counters counts four hashed hashed observations instead rather than not does never sorted sort sorts list order ascending reversed reverse count lookup shifts right by key looks up individually first lastly final combines combined combined numeric components underlying individually divides divides divide filtering filters filter multiplies multiplied multiplication multiplying sorting sorted order values function nonempty numeric array elements combines hashed observations"
    return not (
        set(words(atom))
        - vocab
        - set(words(grammar))
        - set(numbers)
        - {str(n) for n in numbers.values()}
    )


def nli_relation(question, atom, bundle, model):
    """NLI can corroborate a translated fact. The local proof takes priority for known operations."""
    if not model or not bundle.complete:
        return None
    candidates = [
        f
        for f in facts(bundle)
        if f.returned
        or f.operation in {"branch", "increment", "decrement", "mask", "shift", "call"}
    ]
    if not candidates:
        return None
    ranked = sorted(
        candidates,
        key=lambda f: -len(set(words(f.description)) & set(words(atom + " " + question))),
    )[:3]
    if not ranked:
        return None
    for fact, score in zip(ranked, model.infer([(f.description, atom) for f in ranked])):
        if score["entailment"] >= 0.8 and qualifiers(atom, question, bundle, ranked):
            c = next((c for c in bundle.ranges if c.start <= fact.start <= c.end), None)
            if c:
                return Finding(
                    "supported",
                    atom,
                    c,
                    fact.description,
                    "NLI corroborates local fact",
                    bundle.ranges,
                )
    return None
