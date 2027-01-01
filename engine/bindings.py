"""Resolve only a single, explicit Python import in the frozen local inventory."""

import ast


def callees(chunks, edges):
    by_path = {}
    for c in chunks:
        by_path.setdefault((c.repo, c.path), {}).update(enumerate(c.original, c.start))
    trees = {}
    for key, lines in by_path.items():
        if key[1].endswith(".py") and lines:
            try:
                trees[key] = ast.parse(
                    "\n".join(lines.get(i, "") for i in range(1, max(lines) + 1))
                )
            except (ValueError, SyntaxError, RecursionError):
                pass
    for c in chunks:
        target = edges.get(c.key)
        if not target or not c.function or not target.function:
            continue
        name = target.function.name
        tree = trees.get((c.repo, c.path))
        external = trees.get((target.repo, target.path))
        if tree is None or external is None:
            continue
        matches = [
            node
            for node in external.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        ]
        if len(matches) != 1 or matches[0].decorator_list:
            continue
        imports = [
            alias
            for node in tree.body
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
            if (alias.asname or alias.name) == name
        ]
        if len(imports) != 1:
            continue

        def rebound(n):
            return (
                (
                    isinstance(n, ast.Name)
                    and n.id == name
                    and isinstance(n.ctx, (ast.Store, ast.Del))
                )
                or (isinstance(n, ast.arg) and n.arg == name)
                or (
                    isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name == name
                )
            )

        if any(rebound(n) for n in ast.walk(tree)):
            continue
        if any(rebound(n) for n in ast.walk(external) if n is not matches[0]):
            continue
        c.callee = target
