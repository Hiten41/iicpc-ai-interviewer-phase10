"""Answer-independent, question-scoped specifications from checked Python AST shapes."""

import ast
import itertools
import re
from .predicate_paths import trace, branch_table


def parse_scope(s):
    src = s.get("original", s["code"])
    if len(src) > 18000:
        raise ValueError
    fn = ast.parse(src).body[0]
    if (
        not isinstance(fn, ast.FunctionDef)
        or fn.name != s["name"]
        or fn.decorator_list
        or sum(1 for _ in ast.walk(fn)) > 800
    ):
        raise ValueError
    if ast.get_docstring(fn):
        fn.body = fn.body[1:]
    return ast.increment_lineno(fn, s["span"][0] - 1)


def call(node, name):
    return isinstance(node, ast.Call) and ast.unparse(node.func) == name


def name(node):
    return node.id if isinstance(node, ast.Name) else None


def runs(fn, bindings):
    out = []
    for values in bindings:
        r = trace(fn, **values)
        if r["status"] != "resolved":
            return []
        out.append(dict(inputs=values, **r))
    return out


def spec(scopes, question):
    fn = parse_scope(scopes[0])
    args = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    q = question.lower()
    code = ast.unparse(fn)
    body = fn.body

    def make(kind, requirements, wrong, optional=(), paths=(), **facts):
        refs = [
            dict(path=s["path"], start_line=s["span"][0], end_line=s["span"][1]) for s in scopes
        ]
        return dict(
            kind=kind,
            subject=fn.name,
            question=question,
            required=[dict(concept=k, expected=v, evidence=refs) for k, v in requirements.items()],
            optional=optional,
            incorrect=wrong,
            facts=facts,
            evidence=refs,
            paths=paths,
            conditions=[
                ast.unparse(n.test) for n in ast.walk(fn) if isinstance(n, (ast.If, ast.IfExp))
            ],
            branches=branch_table(paths),
            exceptions=sorted({r["exception"] for r in paths if r["exception"]}),
            outcomes=[
                ast.unparse(n) for n in ast.walk(fn) if isinstance(n, (ast.Return, ast.Raise))
            ],
            effects=[r["effects"] for r in paths],
        )

    from .concrete import concrete

    result = concrete(fn, question)
    if result:
        return make(
            "concrete",
            dict(result=repr(result["return"])),
            ["different return value or type"],
            paths=[result],
            params=result["params"],
            value=result["return"],
        )
    if (
        len(args) == 1
        and "datetime.combine" in code
        and re.search("day|date|midnight", q)
        and "zone" in q
    ):
        if not all(isinstance(n, (ast.Return, ast.Assign)) for n in body):
            return
        paths = runs(fn, [dict(params={args[0]: z}) for z in ("input-zone", None)])
        if paths and all(
            isinstance(p["return"], dict) and p["return"].get("hour") == 0 for p in paths
        ):
            obj = paths[0]["return"]
            if obj["day_zone"] != "input-zone" or obj["zone"] not in ("input-zone", None):
                return
            keep = obj["zone"] is not None
            return make(
                "temporal",
                {
                    "day": "current date in input zone",
                    "construction": "propagate zone at midnight" if keep else "naive midnight",
                },
                ["UTC day regardless of input", "opposite zone propagation"],
                ["constructor spelling"],
                paths,
                keep=keep,
            )
    if args and ".decode(" in code and re.search(r"\bstr\b|text mode|string", q) and "read" in q:
        paths = runs(fn, [dict(calls={args[0] + ".read": "sample"})])
        if not paths:
            return
        events = paths[0]["effects"]
        error = paths[0]["exception"]
        if (
            error
            and any(e.get("failure") == "AttributeError" for e in events)
            and any(e.get("caught") == "AttributeError" for e in events)
        ):
            return make(
                "text_error",
                {
                    "attempt": "text has no decode method",
                    "failure": "AttributeError intercepted or implied by translation",
                    "exception": error,
                    "exit": "normal continuation unreachable",
                },
                ["success", "different terminal exception"],
                ["text input is given", "message wording", "literal handler name when implied"],
                paths,
                error=error,
            )
    if not args and "os.getenv(" in code and ("return" in q or "choose" in q):
        # Outer equality preconditions, then two independent environment values and a nullable probe.
        if len(body) != 2 or not isinstance(body[0], ast.If) or not isinstance(body[1], ast.Return):
            return
        outer = body[0]
        if (
            not isinstance(outer.test, ast.BoolOp)
            or not isinstance(outer.test.op, ast.And)
            or len(outer.test.values) != 2
        ):
            return
        given = {}
        for part in outer.test.values:
            if (
                not isinstance(part, ast.Compare)
                or len(part.ops) != 1
                or not isinstance(part.ops[0], ast.Eq)
                or not call(part.left, "os.getenv")
            ):
                return
            if (
                len(part.left.args) != 1
                or not isinstance(part.left.args[0], ast.Constant)
                or not isinstance(part.comparators[0], ast.Constant)
            ):
                return
            given[part.left.args[0].value] = part.comparators[0].value
        gates = [n for n in outer.body if isinstance(n, ast.If)]
        if len(gates) != 2:
            return
        gate, probe = gates
        if not isinstance(gate.test, ast.BoolOp) or len(gate.test.values) != 2:
            return
        flags = [
            c.args[0].value
            for c in gate.test.values
            if call(c, "os.getenv") and len(c.args) == 1 and isinstance(c.args[0], ast.Constant)
        ]
        if len(set(flags) | given.keys()) != 4 or any(type(k) is not str for k in flags):
            return
        if not isinstance(probe.test, ast.Compare) or not isinstance(probe.test.left, ast.Call):
            return
        helper = name(probe.test.left.func)
        fallback = name(body[1].value)
        if len(probe.body) < 1 or not isinstance(probe.body[-1], ast.Return):
            return
        selected = name(probe.body[-1].value)
        if (
            not all([helper, fallback, selected])
            or selected.lower() not in q
            or fallback == selected
        ):
            return
        modules = {n.module: True for n in ast.walk(fn) if isinstance(n, ast.ImportFrom)}
        combinations = list(
            itertools.product((None, "", "nonempty"), (None, "", "nonempty"), (None, "", "found"))
        )
        bindings = [
            dict(
                params={fallback: fallback, selected: selected},
                modules=modules,
                calls={helper: result},
                environment=given | {k: v for k, v in zip(flags, (a, b)) if v is not None},
            )
            for a, b, result in combinations
        ]
        paths = runs(fn, bindings)
        if not paths:
            return
        for (a, b, val), r in zip(combinations, paths):
            expected = selected if not a and not b and val is not None else fallback
            if r["return"] != expected:
                return
        return make(
            "environment",
            {
                "guards": f"both {flags} falsy",
                "probe": helper + " returns non-None",
                "selection": selected + " only under both checks",
            },
            ["truthy flag enables selection", "outer premise suffices", "probe omitted"],
            ["outer comparisons assumed"],
            paths,
            flags=flags,
            helper=helper,
            selected=selected,
            fallback=fallback,
        )
    # A concrete assignment, difference and chained comparison. Check equalities on both ends.
    if (
        len(args) == 3
        and len(body) == 3
        and "abs(" in code
        and re.search("tolerance|difference|bound", q)
    ):
        a, b, d = args
        if [ast.unparse(n) for n in body] != [
            f"{d} = abs({d})",
            f"{body[1].targets[0].id} = {a} - {b}",
            f"return -{d} <= {body[1].targets[0].id} <= {d}",
        ]:
            return
        paths = runs(fn, [dict(params={a: i, b: 0, d: -2}) for i in range(-3, 4)])
        if [r["return"] for r in paths] == [False, True, True, True, True, True, False]:
            return make(
                "magnitude",
                dict(magnitude="absolute tolerance", boundary="both ends inclusive"),
                ["strict inequality", "negative tolerance rejected"],
                paths=paths,
            )
    if (
        len(args) == 2
        and len(body) == 1
        and isinstance(body[0], ast.If)
        and re.search("already|existing", q)
    ):
        guard = body[0]
        if (
            ast.unparse(guard.test) == args[0] + ".tzinfo is not None"
            and len(guard.body) == 1
            and ast.unparse(guard.body[0]) == "return " + args[0]
        ):
            return make(
                "identity",
                dict(identity="return same object", zone="original zone unchanged"),
                ["copy", "replace or convert zone"],
                ["naive branch"],
            )
    if (
        "expanduser(" in code
        and "os.environ.get(" in code
        and len(args) == 2
        and len(body) == 3
        and "order" in q
    ):
        # Verify data dependencies and the called configuration reader, not just the order of names.
        target = body[0].targets[0].id
        helper = name(body[0].value.func)
        a, b = args
        match = next((parse_scope(s) for s in scopes[1:] if s["name"] == helper), None)
        expected = f"""def f():
 {target} = {helper}({a})
 if {target} is None:
    {target} = os.environ.get({a}, '').strip()
    if not {target}:
        {target} = os.path.expanduser({b})
 return {target}"""
        if (
            match
            and "ConfigParser(" in ast.unparse(match)
            and [ast.dump(n) for n in body]
            == [ast.dump(n) for n in ast.parse(expected).body[0].body]
        ):
            return make(
                "fallback",
                dict(
                    config="configuration first",
                    env="stripped nonempty environment second",
                    default="home expansion last",
                ),
                ["environment overrides configuration", "default before environment"],
            )
    if (
        len(body) == 2
        and all(isinstance(n, ast.Try) for n in body)
        and re.search("order|import", q)
    ):
        a, b = body
        if not all(
            len(n.body) == len(n.handlers) == len(n.orelse) == 1
            and isinstance(n.body[0], ast.Import)
            and name(n.handlers[0].type) == "ImportError"
            and not n.finalbody
            for n in body
        ):
            return
        guard = a.orelse[0]
        if (
            ast.unparse(guard.test) != "hasattr(ctypes, 'windll')"
            or a.body[0].names[0].name != "ctypes"
            or b.body[0].names[0].name != "winreg"
        ):
            return
        if not isinstance(a.handlers[0].body[0], ast.Pass) or len(guard.body) != 1 or guard.orelse:
            return
        returns = [name(n.value) for n in (guard.body[0], b.orelse[0], b.handlers[0].body[0])]
        if all(k in v for k, v in zip(("ctypes", "registry", "env"), returns)):
            return make(
                "imports",
                dict(
                    native="windll first",
                    registry="registry if available next",
                    fallback="environment on failed registry import",
                ),
                ["registry before native", "unconditional ctypes"],
                selected=returns,
                import_exception="ImportError",
            )
    if (
        len(args) == 1
        and len(body) == 3
        and isinstance(body[1], ast.For)
        and isinstance(body[1].body[-1], ast.Try)
    ):
        loop = body[1]
        cp = loop.body[0].targets[0].id
        var = loop.target.id
        output = body[0].targets[0].id
        table = loop.body[-1].body[0].value.args[0].value.id
        expected = f"""def f():
 {output} = []
 for {var} in {args[0]}:
    {cp} = ord({var})
    if not {cp}:
        {output}.append('\\x00')
        continue
    try:
        {output}.append({table}[{cp} - 1])
    except IndexError:
        pass
 return ''.join({output})"""
        if [ast.dump(n) for n in body] != [ast.dump(n) for n in ast.parse(expected).body[0].body]:
            return
        if re.search(r"\bzero\b|\bnul\b", q):
            return make(
                "nul",
                dict(preserve="append NUL", skip="continue before lookup"),
                ["discard", "lookup index -1"],
            )
        if re.search("beyond|missing|out.of.range|invalid", q):
            return make(
                "out_of_range",
                dict(skip="character omitted", resume="loop continues"),
                ["propagate exception", "copy character"],
                ["name IndexError"],
                handled="IndexError",
            )
        if re.search("index|assembl", q):
            return make(
                "join",
                dict(offset="ordinal minus one", join="append in input order with empty separator"),
                ["direct index", "reverse", "spaces"],
            )
    if (
        len(args) == 1
        and len(body) == 3
        and isinstance(body[1], ast.FunctionDef)
        and ("converter" in q or "float" in q)
    ):
        inner = body[1]
        f = args[0]
        v = inner.body[0].targets[0].id
        s = inner.args.args[0].arg
        if (
            ast.unparse(body[0]) == f"if {f} is float:\n    return float"
            and ast.unparse(body[-1]) == "return " + inner.name
            and len(inner.body) == 3
            and ast.unparse(inner.body[0]) == f"{v} = {f}({s})"
            and ast.unparse(inner.body[1].test) == f"isinstance({v}, (dict, list))"
            and len(inner.body[1].body) == 1
            and call(inner.body[1].body[0].exc, "ValueError")
            and not inner.body[1].orelse
            and ast.unparse(inner.body[-1]) == "return " + v
        ):
            return make(
                "adapter",
                dict(
                    identity="default unchanged",
                    forbidden="dict and list forbidden for custom callback",
                    failure="ValueError",
                ),
                ["accept containers", "coerce results"],
            )
    if len(scopes) > 1 and re.search("numeric|integer|float", q):
        # Both named functions must be linked by the import and the actual argument, including the match object.
        for scope in scopes[1:]:
            callee = parse_scope(scope)
            cargs = [a.arg for a in callee.args.args]
            if len(cargs) != 2 or len(callee.body) != 2:
                continue
            m, f = cargs
            if (
                ast.unparse(callee.body[0])
                != f"if {m}.group('floatpart'):\n    return {f}({m}.group())"
                or ast.unparse(callee.body[1]) != f"return int({m}.group(), 0)"
            ):
                continue
            for i, n in enumerate(body[:-1]):
                if not (
                    isinstance(n, ast.Assign)
                    and isinstance(n.value, ast.Call)
                    and isinstance(n.value.func, ast.Attribute)
                    and n.value.func.attr == "match"
                ):
                    continue
                var = name(n.targets[0])
                guard = body[i + 1]
                if not isinstance(guard, ast.If) or name(guard.test) != var:
                    continue
                linked = [
                    v
                    for v in ast.walk(guard)
                    if call(v, callee.name)
                    and len(v.args) == 2
                    and name(v.args[0]) == var
                    and name(v.args[1]) in args
                ]
                if linked:
                    return make(
                        "numeric",
                        dict(
                            transfer="regex match passed to converter",
                            fraction="callback for float part",
                            integer="int base zero otherwise",
                        ),
                        ["always use callback", "decimal only"],
                    )
    # Two constant terminal values over one numeric dimension or two boolean dimensions.
    if 1 <= len(args) <= 2 and re.search(r"\bwhen\b|\bunder what\b", q):
        from .relations import compile_relation

        relation = compile_relation(fn, args, q)
        if relation:
            paths = relation.pop("paths")
            return make(
                "relation",
                dict(condition="predicate matches selected outcome", other="complementary return"),
                ["inverted predicate", "swapped returns", "boundary error"],
                paths=paths,
                **relation,
            )
