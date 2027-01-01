"""Evidence certificates for a bounded source snapshot and path-specific call expansion."""

import ast, hashlib, re, textwrap
from .ondemand import lookup
from .behavior import bind


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def span(repo, path, a, b, files):
    if type(a) != int or type(b) != int or not (0 < a <= b and b - a < 450) or path not in files:
        return None
    lines = files[path].splitlines()
    if b > len(lines):
        return None
    text = "\n".join(lines[a - 1 : b])
    return dict(
        type="code",
        repo=repo,
        path=path,
        start_line=a,
        end_line=b,
        quote=text,
        file_sha256=digest(files[path]),
        range_sha256=digest(text),
    )


def certify(repo, files, ref, ledger=None):
    if ref.get("repo") != repo or ref.get("type") != "code":
        return False
    record = span(repo, ref.get("path"), ref.get("start_line"), ref.get("end_line"), files)
    if not record:
        return False
    for k in ("range_sha256", "file_sha256"):
        if k in ref and ref[k] != record[k]:
            return False
    if "quote" in ref and (not ref["quote"] or ref["quote"] not in record["quote"]):
        return False
    if ledger:
        old = ledger.sources.get((repo, record["path"]), {})
        if any(
            i in old and old[i].removesuffix("\r") != v
            for i, v in enumerate(record["quote"].splitlines(), record["start_line"])
        ):
            return False
    return True


def find_dictionary(index, files, root, fn, question):
    """Only static constant-key mappings of unambiguous top-level functions are evidence.
    Keep callee exceptions separate. A possible indirect link cannot justify a veto."""
    results = []
    for stmt in fn.body:
        if (
            not isinstance(stmt, ast.Assign)
            or len(stmt.targets) != 1
            or not isinstance(stmt.targets[0], ast.Name)
        ):
            continue
        x = stmt.value
        if not (
            isinstance(x, ast.Call)
            and isinstance(x.func, ast.Attribute)
            and x.func.attr == "get"
            and isinstance(x.func.value, ast.Name)
            and len(x.args) == 1
            and isinstance(x.args[0], ast.Name)
        ):
            continue
        obj = x.func.value.id
        target = stmt.targets[0].id
        calls = [
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == target
        ]
        if len(calls) != 1:
            continue
        mod, name = root["imports"].get(obj, ("", obj))
        paths = (
            [p for p in files if ("/" + p).endswith("/" + mod + ".py")] if mod else [root["path"]]
        )
        if len(paths) != 1:
            continue
        path = paths[0]
        if len(files[path]) > 192000:
            continue
        tree = ast.parse(files[path])
        defs = [
            n
            for n in tree.body
            if isinstance(n, (ast.Assign, ast.AnnAssign))
            and any(
                isinstance(t, ast.Name) and t.id == name
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
            )
        ]
        if len(defs) != 1 or not isinstance(defs[0].value, ast.Dict):
            continue
        table = defs[0].value
        if any(not isinstance(k, ast.Constant) or type(k.value) != str for k in table.keys):
            continue
        if len({k.value for k in table.keys}) != len(table.keys):
            continue
        hits = [
            (k.value, v.id)
            for k, v in zip(table.keys, table.values)
            if isinstance(v, ast.Name)
            and re.search(r"(?<!\w)" + re.escape(k.value) + r"(?!\w)", question)
        ]
        if len(hits) != 1:
            continue
        key, symbol = hits[0]
        impl = [s for s in index.get(symbol, []) if s["path"] == path]
        if len(impl) != 1:
            continue
        source = impl[0]
        callee = ast.parse(source["code"]).body[0]
        mapping = bind(callee, calls[0])
        if mapping is None or callee.decorator_list:
            continue
        expanded = [source]
        for alias in source["calls"]:
            subs = [s for s in index.get(alias, []) if s["path"] == path]
            if len(subs) == 1 and subs[0] != source and len(expanded) < 3:
                expanded.append(subs[0])
        results.append(
            dict(
                key=key,
                callee=symbol,
                lookup=obj,
                argument=x.args[0].id,
                binding=mapping,
                site=calls[0].lineno,
                table=dict(path=path, span=(defs[0].lineno, defs[0].end_lineno)),
                targets=expanded,
                status="conditional on unchanged dictionary",
                veto=False,
            )
        )
    return results[:2]


def retrieve(repo, files, index, question):
    candidates = lookup(index, question)
    used = []
    code = ""
    for s in candidates:
        if len(code) + len(s["code"]) > 2100:
            break
        used.append(s)
        code += s["code"] + "\n"
    records = []
    issues = []
    for s in used:
        ref = span(repo, s["path"], *s["span"], files)
        if not ref:
            issues.append("invalid source span")
            continue
        fn = ast.parse(textwrap.dedent(ref["quote"])).body[0]
        if not isinstance(fn, ast.FunctionDef) or fn.name != s["name"]:
            issues.append("wrong symbol")
            continue
        if ast.get_docstring(fn):
            fn.body = fn.body[1:]
        if ast.dump(fn) != ast.dump(ast.parse(s["code"]).body[0]):
            issues.append("source AST mismatch")
        records.append(ref)
    extra = []
    links = []
    if used and records:
        fn = ast.parse(records[0]["quote"]).body[0]
        for link in find_dictionary(index, files, used[0], fn, question):
            table = link.pop("table")
            t = span(repo, table["path"], *table["span"], files)
            if not t:
                continue
            new = [t]
            for s in link.pop("targets"):
                ref = span(repo, s["path"], *s["span"], files)
                if ref:
                    new.append(ref)
            if len(new) < 2:
                continue
            links.append(link)
            extra += new
    if len(used) < len(candidates):
        issues.append("source selection truncated")
    return dict(
        code=code,
        primary=records,
        extension=extra,
        links=links,
        symbol=used[0]["name"] if used else None,
        issues=issues,
        eligible=bool(records) and not any(t != "source selection truncated" for t in issues),
    )


def validate(repo, files, material, refs, ledger=None, manifest=None):
    errors = []
    for x in [
        *material["primary"],
        *material["extension"],
        *(r for r in refs if r.get("type") == "code"),
    ]:
        if not certify(repo, files, x, ledger):
            errors.append("invalid citation or mismatched snapshot")
        if manifest is not None and (
            x.get("path") not in manifest
            or digest(files.get(x.get("path"), "")) != manifest.get(x.get("path"))
        ):
            errors.append("file fingerprint changed")
    if not material["eligible"]:
        errors.append("missing or inconsistent selected source")
    return sorted(set(errors))
