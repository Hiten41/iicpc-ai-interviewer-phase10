"""Python-only, snapshot-based symbol graph. Never import or execute a target."""

import ast, copy, io, re, time, tokenize
from collections import defaultdict, Counter
from .ground8 import digest, span

DEFS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
STOP = set(
    "a an the to in of be as its is for and does what which on when do or by that with how why where then this are from will function if it at after before happens would self def can given".split()
)
VERBS = {
    "append": "append add end",
    "extend": "extend collection",
    "remove": "remove collection",
    "discard": "discard item",
    "add": "add item",
    "pop": "remove last item",
    "update": "update merge mapping",
    "setdefault": "insert missing default",
    "replace": "replace text",
    "lower": "lowercase case",
    "upper": "uppercase case",
    "strip": "trim whitespace",
    "lstrip": "leading whitespace",
    "rstrip": "trailing whitespace",
    "join": "join strings separator",
    "split": "split segments",
    "encode": "encode bytes",
    "decode": "decode text",
    "get": "lookup fallback",
    "items": "key value pairs",
    "clear": "clear collection",
    "sort": "sort ordering",
    "reverse": "reverse order",
}


def terms(text):
    words = re.findall(r"[a-z]+|\d+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower())
    return [
        (
            re.sub(r"(?:ies|ing|ed|s)$", lambda m: "y" if m[0] == "ies" else "", w)
            if len(w) > 4
            else w
        )
        for w in words
        if w not in STOP and (len(w) > 1 or w.isdigit())
    ]


def body_nodes(node):
    todo = list(reversed(getattr(node, "body", [])))
    while todo:
        n = todo.pop()
        if isinstance(n, DEFS):
            continue
        yield n
        todo.extend(reversed(list(ast.iter_child_nodes(n))))


def named(node):
    return ast.unparse(node)[:100] if node else ""


def summarize(node):
    for n in body_nodes(node):
        if not hasattr(n, "lineno"):
            continue
        if isinstance(n, ast.Call):
            call = named(n.func)
            op = call.rsplit(".", 1)[-1]
            label = VERBS.get(op, "call")
            if op == "replace" and len(n.args) >= 2:
                label += " " + named(n.args[0]) + " into " + named(n.args[1])
            yield n, "call", label + " " + call
        elif isinstance(n, (ast.If, ast.IfExp, ast.While, ast.Assert)):
            yield n, "condition", "condition " + named(n.test)
        elif isinstance(n, (ast.For, ast.AsyncFor)):
            yield n, "iteration", "iterate " + named(n.iter)
        elif isinstance(n, (ast.Yield, ast.YieldFrom, ast.Return)):
            yield n, "outcome", (
                "return " if isinstance(n, ast.Return) else "yield generator "
            ) + named(n.value)
        elif isinstance(n, ast.ExceptHandler):
            yield n, "handler", "catch error " + named(n.type)
        elif isinstance(n, ast.Raise):
            yield n, "exception", "raise exception " + named(n.exc)
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
            yield n, "mutation", "assign or change " + named(n)
        elif isinstance(n, ast.Attribute):
            yield n, "attribute", named(n)
        elif (
            isinstance(n, ast.Constant)
            and isinstance(n.value, (str, int, float))
            and len(str(n.value)) < 60
        ):
            yield n, "literal", repr(n.value)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            yield n, "import", named(n)


def comments(src):
    out = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                out[tok.start[0]] = tok.string[:150]
    except (tokenize.TokenError, IndentationError):
        pass
    return out


def build(repo, files, deadline):
    started = time.monotonic()
    docs = []
    errors = []
    symbols = defaultdict(list)
    inverted = defaultdict(list)
    for path, src in sorted(files.items()):
        if not path.endswith(".py"):
            continue
        if time.monotonic() > deadline or len(docs) >= 10000:
            errors.append("index budget reached before " + path)
            break
        try:
            tree = ast.parse(src)
        except (SyntaxError, ValueError, RecursionError) as exc:
            errors.append(path + " " + type(exc).__name__)
            continue
        lines = src.splitlines()
        notes = comments(src)
        sha = digest(src)
        imports = {}
        for n in tree.body:
            if isinstance(n, ast.ImportFrom):
                base = (n.module or "").replace(".", "/")
                if n.level:
                    base = "/".join(
                        filter(
                            None,
                            [
                                (
                                    path.rsplit("/", n.level)[0]
                                    if path.count("/") >= n.level
                                    else ""
                                ),
                                base,
                            ],
                        )
                    )
                for a in n.names:
                    imports[a.asname or a.name] = (base, a.name)
            if isinstance(n, ast.Import):
                for a in n.names:
                    imports[a.asname or a.name] = (a.name.replace(".", "/"), "")

        def visit(n, parent="", cls=""):
            if len(docs) >= 10000 or time.monotonic() > deadline:
                if not errors or errors[-1] != "index budget reached":
                    errors.append("index budget reached")
                return
            module = isinstance(n, ast.Module)
            name = "<module>" if module else n.name
            qual = (parent + "." if parent else "") + name
            deco = [named(x) for x in getattr(n, "decorator_list", ())]
            a = 1 if module else min([n.lineno] + [x.lineno for x in n.decorator_list])
            b = len(lines) if module else n.end_lineno
            if b < a:
                return
            kind = (
                "module"
                if module
                else (
                    "class"
                    if isinstance(n, ast.ClassDef)
                    else (
                        "property"
                        if "property" in deco
                        else (
                            "method"
                            if parent == cls and cls
                            else "nested" if parent else "function"
                        )
                    )
                )
            )
            if any(v.endswith("overload") for v in deco):
                return
            raw = lines[a - 1 : b]
            doc = ast.get_docstring(n) or ""
            compact = copy.copy(n)
            compact.body = (
                [x for x in n.body if not isinstance(x, DEFS)]
                if kind in ("module", "class")
                else n.body[:]
            )
            if doc and compact.body:
                compact.body = compact.body[1:]
            if not compact.body and not module:
                compact.body = [ast.Pass()]
            code = ast.unparse(compact)
            args = named(getattr(n, "args", None))
            facts = []
            calls = []
            attrs = []
            outgoing = []
            for x, k, desc in summarize(n):
                if len(facts) >= 300:
                    break
                end = min(x.end_lineno or x.lineno, b)
                if k in ("condition", "handler", "iteration"):
                    end = x.lineno
                facts.append(dict(kind=k, line=x.lineno, end=end, text=desc[:140]))
                if k == "call":
                    calls.append(named(x.func))
                if k == "attribute":
                    attrs.append(x.attr)
                if k == "outcome":
                    outgoing.append(desc)
            ident = f"{path}:{qual}@{a}"
            note = " ".join(
                notes[i] for i in range(a, min(b + 1, a + 100)) if i in notes
            )
            summary = " ".join(
                dict.fromkeys(
                    v["text"]
                    for v in facts
                    if v["kind"] not in ("attribute", "literal", "import")
                )
            )
            semantic = " ".join(
                [
                    qual.replace("_", " "),
                    doc[:310],
                    summary[:330],
                    args[:100],
                    note[:90],
                    code[:120],
                ]
            )
            words = terms(
                " ".join(
                    [qual] * 3
                    + [args, doc[:650], summary[:1100], note[:350], code[:1550]]
                )
            )
            obj = dict(
                uid=ident,
                path=path,
                name=name,
                qual=qual,
                parent=parent,
                owner=cls,
                kind=kind,
                span=(a, b),
                sha256=sha,
                code=code,
                signature=args,
                doc=doc[:650],
                comments=note[:350],
                decorators=deco,
                imports=imports,
                calls=sorted(set(calls)),
                attrs=sorted(set(attrs)),
                facts=facts,
                semantic=semantic,
                terms=Counter(words),
                links=[],
                returns=outgoing[:12],
            )
            idx = len(docs)
            docs.append(obj)
            symbols[name].append(idx)
            for key in set(attrs):
                inverted[(path, cls, key)].append(idx)

            # Include definitions inside branches, stopping at each declaration.
            def scan(block):
                for child in ast.iter_child_nodes(block):
                    if isinstance(child, DEFS):
                        visit(
                            child,
                            "" if module else qual,
                            qual if kind == "class" else cls,
                        )
                    elif isinstance(child, ast.stmt) or isinstance(
                        child, ast.ExceptHandler
                    ):
                        scan(child)

            scan(n)

        try:
            visit(tree)
        except (RecursionError, ValueError, TypeError, OverflowError) as exc:
            errors.append(path + " " + type(exc).__name__)
    for i, d in enumerate(docs):

        def edge(j, kind):
            if i != j and (j, kind) not in d["links"]:
                d["links"].append((j, kind))

        for call in d["calls"][:60]:
            parts = call.split(".")
            mod, symbol = d["imports"].get(parts[0], ("", ""))
            key = parts[-1] if len(parts) > 1 else symbol or parts[0]
            matches = []
            for j in symbols.get(key, [])[:100]:
                other = docs[j]
                if mod:
                    target = mod + ("/" + symbol if len(parts) > 1 and symbol else "")
                    if not any(
                        ("/" + other["path"]).endswith("/" + target + s)
                        for s in (".py", "/__init__.py")
                    ):
                        continue
                elif len(parts) > 1:
                    if (
                        parts[0] not in ("self", "cls")
                        or not d["owner"]
                        or other["owner"] != d["owner"]
                        or other["path"] != d["path"]
                    ):
                        continue
                elif other["path"] != d["path"] or other["parent"] not in (
                    "",
                    d["qual"],
                    d["parent"],
                ):
                    continue
                matches.append(j)
            if len(matches) == 1:
                j = matches[0]
                edge(
                    j,
                    (
                        "return-call"
                        if any(call + "(" in t for t in d["returns"])
                        else "call"
                    ),
                )
                docs[j]["links"].append((i, "caller"))
        if d["owner"]:
            for attr in d["attrs"][:20]:
                peers = inverted[(d["path"], d["owner"], attr)]
                if len(peers) <= 12:
                    for j in peers:
                        edge(j, "attribute")
    return docs, dict(
        files=len(files),
        chunks=len(docs),
        index_seconds=time.monotonic() - started,
        warnings=errors,
    )
