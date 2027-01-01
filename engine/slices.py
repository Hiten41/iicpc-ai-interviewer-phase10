"""Build material obligations from a question and an evidence graph, before seeing an answer."""

import ast
import re
from .predicate_paths import compare, Unknown, Fault


def words(s):
    return re.findall(r"[a-z]+|\d+", re.sub(r"([a-z])([A-Z])", r"\1 \2", s).lower())


def literal(expr):
    try:
        x = ast.parse(expr, mode="eval").body
        if isinstance(x, ast.Constant):
            return x.value
        if isinstance(x, ast.Tuple) and all(isinstance(v, ast.Constant) for v in x.elts):
            return tuple(v.value for v in x.elts)
    except (ValueError, SyntaxError, RecursionError):
        pass


def evidence(record):
    return {
        k: record[k]
        for k in (
            "repository",
            "file",
            "function",
            "start_line",
            "end_line",
            "ast",
            "status",
            "uncertainty",
        )
    }


def deps(graph, sinks):
    seen = set()
    while sinks:
        i = sinks.pop()
        if i in seen:
            continue
        seen.add(i)
        n = graph["nodes"][i]
        for ids in n["dependencies"].values():
            sinks.extend(ids)
        sinks.extend(g["node"] for g in n["guards"])
        for loop in n["loops"]:
            sinks.append(loop)
        for loop in graph["loops"]:
            if set(loop["carried"]) & set(n["uses"]):
                sinks.extend(graph["events"][j]["node"] for j in loop["transitions"])
    return sorted(seen)


def test_points(e, points):
    """Return matching question probes only for a single independent comparison."""
    if len(e["guards"]) != 1:
        return []
    g = e["guards"][0]
    p = ast.parse(g["predicate"], mode="eval").body
    if not isinstance(p, ast.Compare) or len(p.ops) != 1:
        return []
    left, right = p.left, p.comparators[0]

    def dimension(x):
        return isinstance(x, ast.Name) or (
            isinstance(x, ast.Call) and ast.unparse(x.func) == "len" and len(x.args) == 1
        )

    if dimension(left) and isinstance(right, ast.Constant):
        args = lambda v: (v, right.value)
    elif dimension(right) and isinstance(left, ast.Constant):
        args = lambda v: (left.value, v)
    else:
        return []
    try:
        return [v for v in points if compare(p.ops[0], *args(v)) == g["when"]]
    except (Fault, Unknown):
        return []


def equality(guards):
    for g in reversed(guards):
        n = ast.parse(g["predicate"], mode="eval").body
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            if (isinstance(n.ops[0], ast.Eq) and g["when"]) or (
                isinstance(n.ops[0], ast.NotEq) and not g["when"]
            ):
                for term in [n.left, n.comparators[0]]:
                    if isinstance(term, ast.Constant):
                        return term.value


def transition(graph):
    """Guarded, one-step collection transformer. Sizes describe successful paths only."""
    effects = []
    for e in graph["events"]:
        if e["kind"] not in ("mutation", "continue", "break"):
            continue
        obj = e.get("receiver")
        state = "unknown"
        if obj:
            first = [
                n for n in graph["nodes"] if obj in n["defs"] and n["start_line"] < e["start_line"]
            ]
            if any(n["expr"] in ("[]", "list()") for n in first):
                state = "list"
        op = e["op"]
        delta = e.get("delta_if_successful", 0)
        guarded = any(g["predicate"] == obj and g["when"] for g in e["guards"])
        post = {
            "continue": "next iteration, no further body effects",
            "break": "loop exit bypassing else",
            "append": "old sequence followed by argument",
            "extend": "old sequence followed by argument elements",
            "pop": "remove at supplied index or last position",
            "remove": "remove first matching element",
            "insert": "insert at supplied position",
            "reverse": "reverse order",
            "clear": "empty collection",
        }
        effects.append(
            dict(
                **evidence(e),
                event=e["order"],
                loop=e["loops"][-1] if e["loops"] else None,
                trigger=equality(e["guards"]),
                guards=e["guards"],
                collection=obj,
                initial_type=state,
                nonempty_guard=guarded,
                delta_on_success=delta,
                operation=op,
                postcondition=post.get(op, "unmodeled"),
                assumptions="ordinary built-in collection semantics and normal completion"
                if obj
                else "normal transfer",
            )
        )
    return effects


def sequence(graph, loop_id, values):
    """Witness a concrete prefix from a loop effect summary. Refuse unknown filters and aliasing."""
    loop = next(x for x in graph["loops"] if x["header"] == loop_id)
    n = graph["nodes"][loop_id]
    if n["kind"] != "for" or len(values) > 64:
        return None
    items = [v for v in graph["nodes"] if v["kind"] == "iteration" and v["loops"][-1] == loop_id]
    if len(items) != 1:
        return None
    item = items[0]["item"]
    changes = [graph["events"][j] for j in loop["transitions"]]
    if any(e["kind"] not in ("mutation", "break", "continue") for e in changes):
        return None
    if any(
        e["kind"] in ("store", "for", "while", "handler") and loop_id in e["loops"]
        for e in graph["events"]
    ):
        return None
    objects = {e["receiver"] for e in changes if e["kind"] == "mutation"}
    if len(objects) != 1:
        return None
    obj = next(iter(objects))
    if [v["value"] for v in loop["carried"].get(obj, {}).get("initial", [])] not in (
        ["[]"],
        ["list()"],
    ):
        return None
    if any(e["kind"] == "call" and loop_id in e["loops"] for e in graph["events"]):
        return None
    output = []
    history = []
    for value in values:
        if type(value) not in (str, int, bool, type(None)):
            return None
        entry = dict(input=value, before=list(output), events=[])
        stop = False
        for e in changes:
            ok = True
            for g in e["guards"]:
                if g["node"] == loop_id:
                    continue
                t = ast.parse(g["predicate"], mode="eval").body
                flag = True
                while isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not):
                    flag = not flag
                    t = t.operand
                if isinstance(t, ast.Name) and t.id in (obj, item):
                    taken = bool(output if t.id == obj else value)
                elif (
                    isinstance(t, ast.Compare)
                    and len(t.ops) == 1
                    and ast.unparse(t.left) == item
                    and isinstance(t.comparators[0], ast.Constant)
                ):
                    try:
                        taken = compare(t.ops[0], value, t.comparators[0].value)
                    except (Unknown, Fault):
                        return None
                else:
                    return None
                if (taken == flag) != g["when"]:
                    ok = False
                    break
            if not ok:
                continue
            entry["events"].append(e["order"])
            if e["op"] in ("continue", "break"):
                stop = e["op"] == "break"
                break
            args = [value if x == item else literal(x) for x in e.get("positional", [])]
            if any(x is None for x in args):
                return None
            try:
                if e["op"] == "append" and len(args) == 1:
                    output.append(args[0])
                elif e["op"] == "pop" and len(args) < 2:
                    output.pop(*args)
                elif e["op"] == "insert" and len(args) == 2:
                    output.insert(*args)
                elif e["op"] == "remove" and len(args) == 1:
                    output.remove(*args)
                else:
                    return None
            except (IndexError, TypeError, ValueError, OverflowError):
                return None
        entry["after"] = list(output)
        history.append(entry)
        if stop:
            break
    return dict(history=history, result=output, scope="loop only", evidence=evidence(loop))


def specification(graph, q):
    terms = set(words(q.replace(graph["function"], "")))
    nums = list(dict.fromkeys(int(v) for v in re.findall(r"(?<!\w)-?\d{1,8}\b", q)))[:6]
    events = graph["events"]
    intents = set()
    lex = {
        "dispatch": "call calls route routes dispatch invoke invoked delegate path paths branch branches cutoff switch selects selection chooses",
        "argument": "passed pass passes argument arguments parameter parameters forwarded forward receives preserved propagation",
        "order": "then before after order first last next sequence pipeline validate validation normalizes normalized transforms processing",
        "state": "loop iterate iteration list remove removed add append elements items accumulated result segments preserve suffix suffixes collection state modifies modified changes stored updates",
        "exception": "raises exception exceptions errors invalid fails failure validation reject rejects error stops stop catch handle",
        "return": "what returns returned return output gives produce result yields value",
        "condition": "when if condition conditions unless which under whether",
    }
    for kind, labels in lex.items():
        if terms.intersection(labels.split()):
            intents.add(kind)
    args = [p for p in graph["parameters"] if re.search(r"\b" + re.escape(p) + r"\b", q, re.I)]
    if args:
        intents.add("argument")
    if nums:
        intents.add("condition")
    obligations = []

    def add(e, relation, obj, description, **extra):
        obligations.append(
            dict(
                id=len(obligations),
                event=e["order"],
                relation=relation,
                object=obj,
                condition=e["guards"],
                description=description,
                source=evidence(e),
                **extra,
            )
        )

    effects = transition(graph)
    changes = {e["event"]: e for e in effects}
    delegate = [
        e
        for e in events
        if e["kind"] == "call" and e["usage"] in ("return", "assign") and e["guards"]
    ]
    dispatch = bool(delegate and ("dispatch" in intents or nums or "argument" in intents))
    probes = []
    if dispatch:
        for e in delegate:
            selected = test_points(e, nums)
            if nums and not selected:
                continue
            probes += selected
            add(
                e,
                "call",
                e["callee"],
                "call "
                + e["callee"]
                + " with "
                + ", ".join(e["positional"])
                + (" at " + str(selected) if selected else ""),
                points=selected,
            )
        for arg in args:
            passing = [
                e
                for e in delegate
                if arg in e["positional"] or arg in [v for k, v in e["keywords"]]
            ]
            if passing:
                add(
                    passing[0],
                    "pass",
                    arg,
                    "forward " + arg + " to " + ", ".join(e["callee"] for e in passing),
                    destinations=[e["callee"] for e in passing],
                    all_paths=len(passing) == len(delegate),
                    sites=[e["order"] for e in passing],
                )
    for e in events:
        k, op = e["kind"], e["op"]
        if k == "raise" and (not dispatch or "exception" in intents):
            add(
                e,
                "raise",
                op,
                "raise "
                + op
                + " when "
                + " and ".join(
                    g["predicate"] if g["when"] else "not " + g["predicate"] for g in e["guards"]
                ),
                conditional=bool(e["guards"]),
            )
        if k == "handler" and "exception" in intents:
            add(e, "catch", e["value"], "catch " + e["value"])
        if k == "store":
            add(
                e,
                "store",
                e["target"],
                "write " + e["value"] + " to " + e["target"],
                value=e["value"],
            )
        if k == "transform" and op != "len" and not dispatch:
            if (
                op in ("split", "join")
                and effects
                and not terms.intersection(
                    {"join", "split", "assemble", "concatenate", "separator", "output"}
                )
            ):
                continue
            add(
                e,
                op,
                e.get("receiver") or ",".join(e["positional"]),
                op + " " + (e.get("receiver") or "") + " " + ", ".join(e["positional"]),
                arguments=e["positional"],
                repeat=bool(e["loops"]),
            )
        if e["order"] in changes and not dispatch:
            c = changes[e["order"]]
            test = c["trigger"]
            # Focus on named conditional effects if the question mentions a literal.
            guard = " ".join(g["predicate"] for g in e["guards"] if g["when"])
            focus = (
                any(
                    str(a["trigger"]) in guard
                    for a in effects
                    if a["trigger"] is not None and str(a["trigger"]) in q
                )
                and test is not None
            )
            suffix = any("endswith(" in g["predicate"] and g["when"] for g in e["guards"])
            prefix = any("startswith(" in g["predicate"] and g["when"] for g in e["guards"])
            if prefix and not (
                terms & {"beginning", "prefix", "initial", "leading", "start", "starts"}
            ):
                continue
            if suffix and not (terms & {"end", "ends", "ending", "trailing", "suffix", "suffixes"}):
                continue
            if (
                e["loops"]
                and test is None
                and not focus
                and any(a["trigger"] is not None for a in effects)
                and not terms
                & {"otherwise", "ordinary", "other", "remaining", "normal", "all", "output"}
            ):
                continue
            joined = next(
                (
                    a
                    for a in events
                    if a["op"] == "join"
                    and c["collection"] in a["positional"]
                    and a["order"] > e["order"]
                ),
                None,
            )
            result = None
            if joined and e.get("positional") == ["''"] and op == "append":
                result = literal(joined["receiver"])
            add(
                e,
                op,
                c["collection"],
                op + " " + str(c["collection"]) + " " + c["postcondition"] + " when " + guard,
                trigger=test,
                nonempty=c["nonempty_guard"],
                suffix=suffix,
                prefix=prefix,
                separator=result,
                arguments=e.get("positional", []),
            )
    if (
        not obligations
        or "return" in intents
        and "what" not in terms
        and not dispatch
        and not effects
    ):
        for e in events:
            if (
                e["kind"] == "return"
                and e["value"]
                and not (
                    obligations
                    and (
                        e["value"] in graph["locals"]
                        or any(x["node"] == e["node"] and x["kind"] == "transform" for x in events)
                    )
                )
            ):
                add(e, "return", e["value"], "return " + e["value"])
    issues = []
    helpers = []
    for e in events:
        alias = e.get("callee")
        if alias not in graph["helpers"] or "callee_summary" not in e:
            continue
        if not (
            re.search(r"\b" + re.escape(alias) + r"\b", q)
            or ("return" in intents and e["usage"] == "return" and not dispatch)
        ):
            continue
        sub = graph["helpers"][alias]
        if len(helpers) >= 3 or sub["status"] != "resolved":
            issues.append("incomplete helper dependency")
            continue
        helpers.append(alias)
        if not dispatch and e["usage"] == "return":
            obligations[:] = [
                r
                for r in obligations
                if r["relation"] != "return" or events[r["event"]]["node"] != e["node"]
            ]
        for h in sub["events"]:
            if (
                h["kind"] == "transform"
                or h["kind"] == "raise"
                or h["kind"] == "mutation"
                or (
                    h["kind"] == "return"
                    and not any(
                        x["kind"] == "transform" and x["node"] == h["node"] for x in sub["events"]
                    )
                )
            ):
                rel = h["op"]
                obj = (
                    h["value"]
                    if rel == "return"
                    else rel
                    if h["kind"] == "raise"
                    else h.get("receiver")
                )
                obj = e["mapping"].get(obj, obj)
                add(
                    e,
                    rel,
                    obj,
                    rel + " " + str(obj) + " via " + alias,
                    arguments=h.get("positional", []),
                    helper=alias,
                    helper_event=h["order"],
                    conditional=bool(h["guards"]),
                    repeat=bool(h["loops"]),
                )
                obligations[-1].update(source=evidence(h), condition=e["guards"] + h["guards"])
            if h["kind"] == "call" and h["usage"] == "return":
                issues.append("deeper opaque dependency")
    for j, r in enumerate(obligations):
        r["id"] = j
    needed = deps(graph, [events[x["event"]]["node"] for x in obligations])
    if any(
        r["relation"] == "return"
        and r["condition"]
        and literal(r["object"]) is None
        and not r["object"].isidentifier()
        for r in obligations
    ):
        issues.append("unresolved guarded return expression")
    if dispatch and nums and sorted(probes) != sorted(nums):
        issues.append("unresolved or overlapping numeric paths")
    if any(graph["nodes"][i]["status"] != "resolved" for i in needed):
        issues.append("unsupported node in dependency slice")
    if not obligations or len(obligations) > 14:
        issues.append("no bounded coverage specification")
    if not intents:
        issues.append("unclear question scope")
    if (
        any(
            e["kind"] == "call" and e["usage"] == "return" and e["binding_status"] == "unknown"
            for e in events
        )
        and not dispatch
        and "return" in intents
    ):
        issues.append("opaque return dependency")
    if graph["status"] != "resolved":
        issues.append(graph["uncertainty"])
    status = "unknown" if not obligations else "partially_resolved" if issues else "resolved"
    return dict(
        question=q,
        helpers=helpers,
        dimensions=sorted(intents),
        requirements=obligations,
        dependencies=needed,
        ordered=[v["id"] for v in obligations],
        effects=effects,
        status=status,
        uncertainty=issues,
    )
