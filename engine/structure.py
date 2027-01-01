"""Bounded, non-executing syntax inspection with line-addressable observations."""

import importlib
import re
from functools import lru_cache
from pathlib import PurePosixPath

from .evidence import Chunk, clean, short
from .predicates import identifier

GRAMMARS = {
    "py": "python",
    "js": "javascript",
    "jsx": "javascript",
    "ts": "typescript",
    "tsx": "tsx",
    "java": "java",
    "cpp": "cpp",
    "cc": "cpp",
    "hpp": "cpp",
    "h": "cpp",
}
FUNCTIONS = {
    "function_definition",
    "function_declaration",
    "method_definition",
    "method_declaration",
    "constructor_declaration",
    "arrow_function",
}
ACTIONS = {
    "return_statement",
    "throw_statement",
    "raise_statement",
    "break_statement",
    "continue_statement",
    "yield_statement",
    "assignment_expression",
    "augmented_assignment",
    "assignment",
    "update_expression",
    "expression_statement",
    "assert_statement",
}


@lru_cache(maxsize=8)
def parser(lang):
    from tree_sitter import Language, Parser

    module = importlib.import_module("tree_sitter_" + ("typescript" if lang == "tsx" else lang))
    fn = getattr(module, "language_" + lang if lang in {"typescript", "tsx"} else "language")
    return Parser(Language(fn()))


def raw(n):
    return n.text.decode("utf8", "replace") if n is not None else ""


def describe(condition, action):
    cond = condition.strip()
    if cond.startswith("(") and cond.endswith(")"):
        cond = cond[1:-1]
    cond = re.sub(
        r"static_cast<\w+>\((\w+)\)\s*!=\s*(\w+)",
        r"converting \1 back changes the original \2",
        cond,
    )
    cond = identifier(cond)
    for op, word in [
        ("!==", " differs from "),
        ("===", " equals "),
        ("!=", " differs from "),
        ("==", " equals "),
        (">=", " is at least "),
        ("<=", " is at most "),
        ("||", " or "),
        ("&&", " and "),
    ]:
        cond = cond.replace(op, word)
    action = action.strip().rstrip(";")
    thrown = re.match(r"(?:raise|throw)\s+(?:new\s+)?([\w.]+)", action)
    if thrown:
        result = "throws the exception " + thrown[1]
    elif action.startswith("return "):
        result = "returns " + identifier(action[7:])
    elif action == "break":
        result = "stops the loop"
    elif action == "continue":
        result = "skips this iteration"
    else:
        result = "executes " + action
    return short("When " + cond + ", the code " + result + ".", 330)


def branches(repo, path, source):
    suffix = PurePosixPath(path).suffix[1:].lower()
    lang = GRAMMARS.get(suffix, "cpp" if not suffix and "include/" in path else None)
    if not lang or len(source) > 192000:
        return []
    try:
        root = parser(lang).parse(source.encode()).root_node
    except (ImportError, ValueError, TypeError, RuntimeError):
        return []
    lines = source.split("\n")
    stack = [(root, "")]
    output = []
    visited = 0
    while stack and len(output) < 24 and visited < 18000:
        node, name = stack.pop()
        visited += 1
        if node.type in FUNCTIONS:
            decl = node.child_by_field_name("name") or node.child_by_field_name("declarator")
            name = raw(decl).split("(")[0].strip()[:70]
        if node.type == "if_statement" and not node.has_error:
            cond = node.child_by_field_name("condition")
            body = node.child_by_field_name("consequence")
            if body and body.type in {"compound_statement", "statement_block", "block"}:
                body = next(
                    (child for child in body.named_children if "comment" not in child.type), None
                )
            if (
                cond
                and body
                and body.type in ACTIONS
                and body.end_point.row - node.start_point.row < 9
            ):
                guard, action = raw(cond), raw(body)
                if (
                    len(guard) < 180
                    and len(action) < 210
                    and clean(guard)
                    and clean(action)
                    and guard.strip(" ()") not in {"true", "True", "false", "False", "1", "0"}
                    and not any(c in guard + action for c in ["//", "/*", "<#"])
                ):
                    fact = describe(guard, action)
                    output.append(
                        Chunk(
                            repo,
                            path,
                            node.start_point.row + 1,
                            body.end_point.row + 1,
                            name,
                            "\n".join(lines[node.start_point.row : body.end_point.row + 1]),
                            (fact,),
                            (),
                        )
                    )
        stack.extend((child, name) for child in reversed(node.named_children) if child.is_named)
    return output
