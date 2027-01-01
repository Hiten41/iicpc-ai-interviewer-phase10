"""Small source-linked Python behavior graph. No target imports or execution."""

import ast
from collections import defaultdict, deque
from .verification import linked, original

MUTATIONS = {
    "append": 1,
    "extend": None,
    "insert": 1,
    "pop": -1,
    "remove": -1,
    "clear": None,
    "add": None,
    "update": None,
    "discard": None,
    "sort": 0,
    "reverse": 0,
}
TRANSFORMS = set(
    "lower upper casefold capitalize replace strip lstrip rstrip encode decode split rsplit join sub translate normalize sorted reversed filter map int float str bool bytes tuple list dict set sum min max len any all".split()
)


def render(n):
    return ast.unparse(n) if n is not None else "None"


def variables(n):
    return (
        sorted(
            {v.id for v in ast.walk(n) if isinstance(v, ast.Name) and isinstance(v.ctx, ast.Load)}
        )
        if n
        else []
    )


def target(n):
    if isinstance(n, ast.Name):
        return [n.id]
    if isinstance(n, (ast.Tuple, ast.List)):
        return sum((target(v) for v in n.elts), [])
    return []


def params(fn):
    p = fn.args
    return [a.arg for a in p.posonlyargs + p.args + p.kwonlyargs] + [
        a.arg for a in (p.vararg, p.kwarg) if a
    ]


def bind(fn, call):
    p = fn.args
    formal = [x.arg for x in p.posonlyargs + p.args]
    if (
        p.kwarg
        or p.vararg
        or len(call.args) > len(formal)
        or any(isinstance(a, ast.Starred) for a in call.args)
    ):
        return None
    mapping = {k: render(v) for k, v in zip(formal, call.args)}
    for kw in call.keywords:
        if kw.arg is None or kw.arg in mapping or kw.arg not in params(fn)[len(p.posonlyargs) :]:
            return None
        mapping[kw.arg] = render(kw.value)
    for a, value in list(zip(formal[len(formal) - len(p.defaults) :], p.defaults)) + [
        (k.arg, v) for k, v in zip(p.kwonlyargs, p.kw_defaults) if v
    ]:
        mapping.setdefault(a, render(value))
    return mapping if set(mapping) == set(params(fn)) else None


def parse(s):
    if len(s["original"]) > 18000:
        raise ValueError("source budget")
    fn = ast.parse(s["original"]).body[0]
    if (
        not isinstance(fn, ast.FunctionDef)
        or fn.name != s["name"]
        or fn.decorator_list
        or sum(1 for _ in ast.walk(fn)) > 900
    ):
        raise ValueError("unsupported definition or size")
    if ast.get_docstring(fn):
        fn.body = fn.body[1:]
    return ast.increment_lineno(fn, s["span"][0] - 1)


class Graph:
    def __init__(self, repo, s, fn, targets):
        self.fn, self.targets, self.scope = fn, targets, s
        self.origin = dict(repository=repo, file=s["path"], function=fn.name)
        self.nodes = []
        self.links = []
        self.raw = {}
        self.issues = []
        self.events = []
        self.locals = set(params(fn))
        self.exit = self.node(fn, "exit")
        self.failure = self.node(fn, "exception_exit")
        self.entry = self.node(fn, "entry", defs=params(fn))
        start = self.suite(fn.body, self.exit, None, None, (), ())
        self.edge(self.entry, start, "enter")
        self.flow()
        self.actions()

    def fact(self, n, why="", status="resolved", **data):
        return dict(
            **self.origin,
            start_line=n.lineno,
            end_line=n.end_lineno,
            ast=type(n).__name__,
            status=status,
            uncertainty=why,
            **data,
        )

    def node(self, n, op, defs=(), expr=None, loops=(), reason="", **data):
        i = len(self.nodes)
        if i >= 165:
            raise ValueError("statement budget")
        self.raw[i] = (n, expr)
        self.locals.update(defs)
        if expr and any(
            isinstance(
                x,
                (
                    ast.Await,
                    ast.Yield,
                    ast.YieldFrom,
                    ast.Lambda,
                    ast.NamedExpr,
                    ast.ListComp,
                    ast.DictComp,
                    ast.GeneratorExp,
                    ast.SetComp,
                ),
            )
            for x in ast.walk(expr)
        ):
            reason = "expression with separate scope or suspended effects"
        if reason:
            self.issues.append(reason)
        self.nodes.append(
            self.fact(
                n,
                reason,
                "unsupported" if reason else "resolved",
                id=i,
                kind=op,
                expr=render(expr) if expr else "",
                defs=list(defs),
                uses=variables(expr),
                loops=list(loops),
                **data,
            )
        )
        return i

    def edge(self, src, dest, kind):
        if dest is None:
            raise ValueError("orphan loop control")
        self.links.append((src, dest, kind))

    def suite(self, stmts, after, brk, cont, handlers, loops):
        nxt = after
        for n in reversed(stmts):
            if isinstance(n, ast.If):
                i = self.node(n, "predicate", expr=n.test, loops=loops)
                for label, suite in [("true", n.body), ("false", n.orelse)]:
                    self.edge(i, self.suite(suite, nxt, brk, cont, handlers, loops), label)
            elif isinstance(n, (ast.While, ast.For)):
                isfor = isinstance(n, ast.For)
                i = self.node(
                    n, "for" if isfor else "while", expr=n.iter if isfor else n.test, loops=loops
                )
                first = self.suite(n.body, i, nxt, i, handlers, loops + (i,))
                if isfor:
                    assign = self.node(
                        n, "iteration", target(n.target), loops=loops + (i,), item=render(n.target)
                    )
                    self.edge(assign, first, "next")
                    first = assign
                self.edge(i, first, "iterate")
                self.edge(i, self.suite(n.orelse, nxt, brk, cont, handlers, loops), "exhausted")
            elif isinstance(n, ast.Try) and not n.finalbody:
                normal = self.suite(n.orelse, nxt, brk, cont, handlers, loops)
                new = []
                for h in n.handlers:
                    j = self.node(
                        h,
                        "handler",
                        [h.name] if h.name else [],
                        h.type,
                        loops,
                        handler=render(h.type) if h.type else "*",
                    )
                    self.edge(j, self.suite(h.body, nxt, brk, cont, handlers, loops), "handle")
                    new.append(j)
                i = self.node(n, "try", loops=loops)
                self.edge(
                    i,
                    self.suite(n.body, normal, brk, cont, tuple(new) + handlers, loops),
                    "protected",
                )
            elif isinstance(n, (ast.Break, ast.Continue)):
                k = "break" if isinstance(n, ast.Break) else "continue"
                i = self.node(n, k, loops=loops)
                self.edge(i, brk if k == "break" else cont, k)
            elif isinstance(n, ast.Return):
                i = self.node(n, "return", expr=n.value, loops=loops)
                self.edge(i, self.exit, "return")
            elif isinstance(n, ast.Raise):
                exc = (
                    render(n.exc.func if isinstance(n.exc, ast.Call) else n.exc)
                    if n.exc
                    else "re-raise"
                )
                i = self.node(
                    n, "raise", expr=n.exc, loops=loops, exception=exc, cause=render(n.cause)
                )
                hit = next(
                    (
                        h
                        for h in handlers
                        if self.nodes[h]["handler"] in (exc, "*", "Exception", "BaseException")
                    ),
                    None,
                )
                self.edge(i, hit if hit is not None else self.failure, "raise")
                if handlers and hit is None:
                    self.issues.append("exception hierarchy unresolved")
            else:
                ts = (
                    n.targets
                    if isinstance(n, ast.Assign)
                    else [n.target]
                    if isinstance(n, (ast.AnnAssign, ast.AugAssign))
                    else []
                )
                defs = sum((target(t) for t in ts), [])
                value = getattr(n, "value", None)
                reason = (
                    ""
                    if ts or isinstance(n, (ast.Expr, ast.Pass))
                    else "unsupported " + type(n).__name__
                )
                if value and any(
                    isinstance(
                        x,
                        (
                            ast.Await,
                            ast.Yield,
                            ast.YieldFrom,
                            ast.Lambda,
                            ast.NamedExpr,
                            ast.ListComp,
                            ast.DictComp,
                            ast.GeneratorExp,
                            ast.SetComp,
                        ),
                    )
                    for x in ast.walk(value)
                ):
                    reason = "expression with separate scope or suspended effects"
                i = self.node(
                    n,
                    "assign" if ts else "expression",
                    defs,
                    value,
                    loops,
                    reason,
                    targets=list(map(render, ts)),
                )
                if isinstance(n, ast.AugAssign):
                    self.nodes[i]["uses"] = sorted(set(self.nodes[i]["uses"] + defs))
                    self.nodes[i]["update"] = type(n.op).__name__
                if ts and not defs:
                    self.nodes[i]["uses"] += variables(ts[0])
                self.edge(i, nxt, "next")
            expr = self.raw[i][1]
            if expr and any(
                isinstance(x, (ast.Call, ast.Subscript, ast.Attribute, ast.BinOp))
                for x in ast.walk(expr)
            ):
                self.nodes[i]["may_fail"] = True
                for j in (*handlers, self.failure):
                    self.edge(i, j, "possible_exception")
            nxt = i
        return nxt

    def flow(self):
        succ = defaultdict(list)
        for a, b, k in self.links:
            succ[a].append((b, k))
        self.succ = succ
        reach = {self.entry: {}}
        q = deque([self.entry])
        turns = 0
        while q:
            turns += 1
            if turns > 3000:
                raise ValueError("dataflow iteration budget")
            i = q.popleft()
            before = reach[i]
            after = before | {v: {i} for v in self.nodes[i]["defs"]}
            for j, kind in succ[i]:
                state = before if kind == "possible_exception" else after
                if j not in reach:
                    reach[j] = state.copy()
                    q.append(j)
                else:
                    diff = False
                    for v, ids in state.items():
                        old = reach[j].get(v, set())
                        if not ids <= old:
                            reach[j][v] = old | ids
                            diff = True
                    if diff:
                        q.append(j)

        def path(start, stop):
            seen = set()
            todo = [start]
            while todo:
                x = todo.pop()
                if x in seen or x == stop:
                    continue
                seen.add(x)
                todo.extend(y for y, k in succ[x] if k != "possible_exception")
            return seen

        self.reach = reach
        for n in self.nodes:
            i = n["id"]
            n["reachable"] = i in reach
            n["dependencies"] = {v: sorted(reach.get(i, {}).get(v, ())) for v in n["uses"]}
            n["guards"] = []
            n["successors"] = [dict(node=j, edge=k) for j, k in succ[i]]
        for n in self.nodes:
            i = n["id"]
            if n["kind"] not in ("predicate", "for", "while"):
                continue
            a, b = succ[i][:2]
            yes, no = path(a[0], i), path(b[0], i)
            for j in yes ^ no:
                if all(k in self.nodes[j]["loops"] for k in n["loops"]) and self.nodes[j][
                    "kind"
                ] not in ("exit", "exception_exit"):
                    self.nodes[j]["guards"].append(dict(node=i, when=j in yes, predicate=n["expr"]))
        for n in self.nodes:
            n["guards"].sort(key=lambda g: self.nodes[g["node"]]["start_line"])
            if n["kind"] == "handler":
                end = path(n["id"], None)
                n["translations"] = [
                    k
                    for k in end
                    if self.nodes[k]["kind"] == "raise"
                    and self.nodes[k]["end_line"] <= n["end_line"]
                ]
                n["continues"] = any(
                    self.nodes[k]["start_line"] > n["end_line"] for k in end
                ) or any(self.nodes[k]["kind"] == "return" for k in end)
        self.rounds = turns

    def actions(self):
        def emit(node, n, guards, kind, **fields):
            rec = self.fact(
                n,
                node["uncertainty"],
                node["status"],
                node=node["id"],
                kind=kind,
                guards=guards,
                loops=node["loops"],
                dependencies=node["dependencies"],
                **fields,
            )
            self.events.append(rec)
            if len(self.events) > 220:
                raise ValueError("event budget")
            return rec

        def scan(x, node, guards, usage):
            if x is None:
                return
            if isinstance(x, ast.IfExp):
                scan(x.test, node, guards, "condition")
                for flag, arm in [(True, x.body), (False, x.orelse)]:
                    scan(
                        arm,
                        node,
                        guards + [dict(node=node["id"], predicate=render(x.test), when=flag)],
                        usage,
                    )
                return
            if isinstance(x, ast.BoolOp):
                for item in x.values:
                    scan(item, node, guards, usage)
                    guards = guards + [
                        dict(
                            node=node["id"], predicate=render(item), when=isinstance(x.op, ast.And)
                        )
                    ]
                return
            if not isinstance(x, ast.Call):
                for y in ast.iter_child_nodes(x):
                    if isinstance(y, ast.expr):
                        scan(y, node, guards, "operand")
                return
            if isinstance(x.func, ast.Attribute):
                scan(x.func.value, node, guards, "receiver")
            for arg in x.args + [k.value for k in x.keywords]:
                scan(arg, node, guards, "argument")
            callee = render(x.func)
            base = callee.rsplit(".", 1)[-1]
            receiver = render(x.func.value) if isinstance(x.func, ast.Attribute) else None
            goal = self.targets.get(callee)
            if callee in self.locals:
                goal = None
            mapping = bind(goal[1], x) if goal else None
            effect = base in MUTATIONS and receiver is not None
            rec = emit(
                node,
                x,
                guards,
                "mutation"
                if effect
                else "transform"
                if base in TRANSFORMS and not goal
                else "call",
                op=base,
                receiver=receiver,
                callee=callee,
                positional=list(map(render, x.args)),
                keywords=[(k.arg, render(k.value)) for k in x.keywords],
                mapping=mapping,
                usage=usage,
                implementation=goal[0]["path"] if goal else None,
                binding_status="resolved" if mapping is not None else "unknown",
                binding_reason=""
                if mapping is not None
                else "no unique static definition or ambiguous arguments",
            )
            if effect:
                local = receiver in self.locals and receiver not in params(self.fn)
                rec.update(
                    delta_if_successful=MUTATIONS[base],
                    state="local binding" if local else "possibly external",
                    precondition="nonempty and valid index"
                    if base == "pop"
                    else "member present"
                    if base == "remove"
                    else None,
                )

        for node in sorted(self.nodes, key=lambda n: (n["start_line"], -n["id"])):
            if not node["reachable"] or node["kind"] in ("entry", "exit", "exception_exit"):
                continue
            n, x = self.raw[node["id"]]
            g = node["guards"]
            scan(x, node, g, node["kind"])
            if node["kind"] == "assign":
                for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    if isinstance(t, (ast.Subscript, ast.Attribute)):
                        emit(
                            node,
                            n,
                            g,
                            "store",
                            op="store",
                            receiver=render(t.value),
                            target=render(t),
                            value=render(x),
                            state="possibly external",
                            update=node.get("update", "set"),
                        )
            if node["kind"] in (
                "return",
                "raise",
                "break",
                "continue",
                "handler",
                "assign",
                "while",
                "for",
            ):
                emit(
                    node,
                    n,
                    g,
                    node["kind"],
                    op=node.get("exception", node["kind"]),
                    value=node["expr"],
                    outputs=node.get("targets", []),
                )
        for idx, e in enumerate(self.events):
            e["order"] = idx

    def summary(self):
        loops = []
        for n in self.nodes:
            if n["kind"] not in ("for", "while"):
                continue
            i = n["id"]
            body = {v["id"] for v in self.nodes if i in v["loops"]}
            changes = [
                e
                for e in self.events
                if i in e["loops"]
                and e["kind"] in ("mutation", "assign", "continue", "break", "return", "raise")
            ]
            names = {e["receiver"] for e in changes if e["kind"] == "mutation"} | {
                v for j in body for v in self.nodes[j]["defs"]
            }
            carried = {}
            for v in names:
                incoming = self.reach.get(i, {}).get(v, set())
                if incoming - body:
                    carried[v] = dict(
                        initial=[
                            dict(node=k, value=self.nodes[k]["expr"] or "parameter")
                            for k in sorted(incoming - body)
                        ],
                        back_definitions=sorted(incoming & body),
                        updates=[
                            e["order"]
                            for e in changes
                            if e.get("receiver") == v or v in e.get("outputs", [])
                        ],
                    )
            loops.append(
                self.fact(
                    self.raw[i][0],
                    "transition summary only, termination not proven",
                    "partially_resolved",
                    header=i,
                    condition=n["expr"],
                    carried=carried,
                    transitions=[e["order"] for e in changes],
                    backedges=[a for a, b, k in self.links if b == i and a in body],
                    termination="exhaustion" if n["kind"] == "for" else "false guard",
                    abrupt=[
                        e["order"] for e in changes if e["kind"] in ("break", "raise", "return")
                    ],
                )
            )
        return self.fact(
            self.fn,
            "; ".join(sorted(set(self.issues))),
            "partially_resolved" if self.issues else "resolved",
            signature=render(self.fn.args),
            parameters=params(self.fn),
            locals=sorted(self.locals - set(params(self.fn))),
            external=sorted({v for n in self.nodes for v in n["uses"] if v not in self.locals}),
            nodes=self.nodes,
            events=self.events,
            loops=loops,
            iterations=self.rounds,
            unresolved_calls=[
                e["order"] for e in self.events if e.get("binding_status") == "unknown"
            ],
            status_scope="syntactic transfers and reaching bindings only. Dynamic dispatch and exceptions are assumptions.",
        )


def analyze(repo, files, index, question):
    scopes = original(files, linked(index, question)[:1])
    if not scopes:
        return None
    root = scopes[0]
    # Resolve aliases to one same-module or imported implementation. Never guess between duplicates.
    targets = {}
    for called in root["calls"][:32]:
        mod, symbol = root["imports"].get(called, ("", called))
        matches = [
            s
            for s in index.get(symbol, [])
            if (("/" + s["path"]).endswith("/" + mod + ".py") if mod else s["path"] == root["path"])
        ]
        if len(matches) == 1 and matches[0] != root and len(targets) < 4:
            material = original(files, matches)
            if material:
                try:
                    targets[called] = (material[0], parse(material[0]))
                except (SyntaxError, ValueError, RecursionError):
                    pass
    g = Graph(repo, root, parse(root), targets)
    data = g.summary()
    data["helpers"] = {}
    for alias, (s, fn) in targets.items():
        if not any(
            e.get("callee") == alias and e.get("mapping") is not None for e in data["events"]
        ):
            continue
        try:
            data["helpers"][alias] = Graph(repo, s, fn, {}).summary()
        except (SyntaxError, ValueError, RecursionError):
            continue
    for e in data["events"]:
        alias = e.get("callee")
        if alias not in data["helpers"] or not e["mapping"]:
            continue
        helper = data["helpers"][alias]
        e["callee_summary"] = dict(
            file=helper["file"],
            function=helper["function"],
            status=helper["status"],
            uncertainty=helper["uncertainty"],
            inputs={
                k: dict(
                    actual=v,
                    definitions={
                        x: e["dependencies"].get(x, [])
                        for x in variables(ast.parse(v, mode="eval"))
                    },
                )
                for k, v in e["mapping"].items()
            },
            exits=[
                dict(
                    event=x["order"],
                    node=x["node"],
                    kind=x["kind"],
                    expression=x["value"],
                    condition=x["guards"],
                )
                for x in helper["events"]
                if x["kind"] in ("return", "raise")
            ],
            consumers=[
                n["id"]
                for n in data["nodes"]
                if any(e["node"] in ids for ids in n["dependencies"].values())
            ],
        )
    return data
