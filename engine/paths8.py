"""Explicit call-site, handler and exit provenance. Never equate a caller and a callee."""

import ast
from .selective8 import scope, fact
from .behavior import bind
from .ground8 import span


def graph(material, files, index):
    if not material["primary"]:
        return []
    start = material["primary"][0]
    events = []

    def walk(ref, seen, via):
        if len(seen) > 2 or len(events) > 64:
            return []
        fn = scope(ref)
        if not fn or len(ref["quote"]) > 16000:
            return []
        names = [
            s
            for s in index.get(fn.name, [])
            if s["path"] == ref["path"] and s["span"][0] == ref["start_line"]
        ]
        if len(names) != 1:
            return []
        info = names[0]
        local = {p.arg for p in ast.walk(fn) if isinstance(p, ast.arg)} | {
            n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        raised = []

        def visit(block, guards, handlers):
            active = guards[:]
            for stmt in block:
                if len(events) > 64:
                    return
                if isinstance(stmt, ast.If):
                    cond = ast.unparse(stmt.test)
                    visit(stmt.body, active + [cond], handlers)
                    visit(stmt.orelse, active + ["not (" + cond + ")"], handlers)
                    terminal = lambda b: bool(b and isinstance(b[-1], (ast.Return, ast.Raise)))
                    if terminal(stmt.body) and terminal(stmt.orelse):
                        return
                    if terminal(stmt.body):
                        active = active + ["not (" + cond + ")"]
                    if terminal(stmt.orelse):
                        active = active + [cond]
                    continue
                if isinstance(stmt, ast.Try):
                    intercept = []
                    for h in stmt.handlers:
                        label = ast.unparse(h.type) if h.type else "*"
                        if h.body and isinstance(h.body[0], ast.Raise):
                            x = h.body[0].exc
                            effect = (
                                ast.unparse(x.func if isinstance(x, ast.Call) else x)
                                if x
                                else "re-raise"
                            )
                        else:
                            effect = "caught, inspect handler"
                        intercept.append(dict(type=label, line=h.lineno, effect=effect))
                        visit(h.body, active + ["handler " + label], handlers)
                    visit(stmt.body, active, intercept + handlers)
                    visit(stmt.orelse, active + ["normal completion"], handlers)
                    visit(stmt.finalbody, active + ["finally"], handlers)
                    continue
                if isinstance(stmt, ast.Raise):
                    x = stmt.exc
                    exc = ast.unparse(x.func if isinstance(x, ast.Call) else x) if x else "re-raise"
                    item = fact(
                        ref,
                        fn,
                        stmt,
                        "explicit raise",
                        exception=exc,
                        guards=active,
                        via=via,
                        handlers=handlers,
                        propagation="conditional" if handlers or active else "direct",
                        veto=False,
                    )
                    events.append(item)
                    raised.append(item)
                    return
                if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Return, ast.Expr)):
                    continue
                expr = stmt.value
                if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
                    alias = expr.func.id
                    mod, sym = info["imports"].get(alias, ("", alias))
                    matches = [
                        s
                        for s in index.get(sym, [])
                        if (
                            ("/" + s["path"]).endswith("/" + mod + ".py")
                            if mod
                            else s["path"] == ref["path"]
                        )
                    ]
                    descriptor = dict(
                        alias=alias,
                        caller=fn.name,
                        site=expr.lineno,
                        caller_file=ref["path"],
                        guards=active,
                        handlers=handlers,
                    )
                    entry = fact(
                        ref,
                        fn,
                        expr,
                        "call",
                        binding=None,
                        resolution="UNKNOWN",
                        veto=False,
                        **descriptor,
                    )
                    events.append(entry)
                    if len(matches) == 1 and alias not in local and alias not in seen:
                        impl = matches[0]
                        dep = span(ref["repo"], impl["path"], *impl["span"], files)
                        if not dep:
                            continue
                        child = scope(dep)
                        lines = files[impl["path"]].splitlines()
                        if not child or (
                            dep["start_line"] > 1
                            and lines[dep["start_line"] - 2].lstrip().startswith("@")
                        ):
                            continue
                        mapping = bind(child, expr)
                        if mapping is None:
                            continue
                        entry.update(
                            binding=mapping,
                            resolution="static binding only",
                            callee=child.name,
                            callee_file=dep["path"],
                        )
                        for ex in walk(dep, seen + [alias], via + [descriptor]):
                            catch = next(
                                (
                                    h
                                    for h in handlers
                                    if h["type"]
                                    in (ex["exception"], "Exception", "BaseException", "*")
                                ),
                                None,
                            )
                            effect = (
                                catch["effect"]
                                if catch
                                else "unresolved handler hierarchy"
                                if handlers
                                else "may propagate"
                            )
                            entry.setdefault("exceptions", []).append(
                                dict(
                                    origin=ex["function"],
                                    line=ex["start_line"],
                                    exception=ex["exception"],
                                    callee_guards=ex["guards"],
                                    caller_guards=active,
                                    handler=catch,
                                    effect=effect,
                                )
                            )
                if isinstance(stmt, ast.Return):
                    return

        visit(fn.body, [], [])
        return raised

    walk(start, [material["symbol"]], [])
    for link in material["links"]:
        for ref in material["extension"]:
            if not ref["quote"].lstrip().startswith("def "):
                continue
            fn = scope(ref)
            if fn and fn.name == link["callee"]:
                walk(
                    ref,
                    [fn.name],
                    [
                        dict(
                            caller=material["symbol"],
                            site=link["site"] + start["start_line"] - 1,
                            lookup=link["lookup"],
                            binding=link["binding"],
                            guards=[link["argument"] + " == " + repr(link["key"])],
                            resolution=link["status"],
                        )
                    ],
                )
    return events
