"""Bounded local return-value slicing. Source ranges are inclusive, one-based Git blob lines."""

from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from pathlib import PurePosixPath
import re

from .structure import FUNCTIONS, GRAMMARS, parser, raw

IDENT = re.compile(r"[A-Za-z_$][\w$]*")
LOOPS = {
    "for_statement",
    "enhanced_for_statement",
    "for_in_statement",
    "while_statement",
    "for_range_loop",
    "do_statement",
}
BRANCH = {
    "if_statement",
    "else_clause",
    "else_if_clause",
    "conditional_expression",
    "ternary_expression",
    "switch_statement",
    "catch_clause",
}
DEFS = {
    "variable_declarator",
    "assignment",
    "assignment_expression",
    "augmented_assignment",
    "init_declarator",
    "update_expression",
}
CALLS = {"call", "call_expression", "method_invocation"}
FACT_TYPES = {
    "break_statement",
    "continue_statement",
    "throw_statement",
    "raise_statement",
    "return_statement",
    "yield_statement",
}


def field(n, *names):
    return next((v for k in names if (v := n.child_by_field_name(k)) is not None), None)


@dataclass(frozen=True)
class Step:
    kind: str
    start: int
    end: int
    text: str
    target: str = ""
    expr: str = ""
    controls: tuple = ()


@dataclass
class Function:
    name: str
    signature: str
    start: int
    lines: tuple
    steps: tuple
    errors: tuple
    shadowed: frozenset

    @property
    def end(self):
        return self.start + len(self.lines) - 1

    @cached_property
    def digest(self):
        return sha256("\n".join(self.lines).encode()).hexdigest()

    @cached_property
    def dependencies(self):
        """May-def slice with a fixed point for loop-carried uses. Divergent definitions are retained."""
        selected = {
            i for i, s in enumerate(self.steps) if s.kind in FACT_TYPES or s.kind == "effect"
        }
        needed = set()
        for _ in range(len(self.steps) + 1):
            size = len(selected)
            for i in list(selected):
                s = self.steps[i]
                needed.update(IDENT.findall(s.expr or s.text))
                selected.update(s.controls)
            for i, s in enumerate(self.steps):
                if s.target and s.target in needed:
                    selected.add(i)
            if len(selected) == size:
                break
        return tuple(self.steps[i] for i in sorted(selected))


def function_steps(node, body):
    steps = []
    todo = [(body, ())]
    issues = []
    while todo and len(steps) < 350:
        n, controls = todo.pop()
        if n.type in FUNCTIONS:
            continue
        typ = n.type
        start, end = n.start_point.row + 1, n.end_point.row + 1
        if typ in BRANCH | LOOPS:
            cond = field(n, "condition", "right", "value")
            block = field(n, "consequence", "body")
            # Use the syntactic header only. A one-line body can share that same source line.
            header = (
                n.text[: block.start_byte - n.start_byte] if block else n.text.split(b"\n", 1)[0]
            )
            txt = header.decode("utf8", "replace").strip()
            k = len(steps)
            steps.append(
                Step(
                    "loop" if typ in LOOPS else "guard",
                    start,
                    min(end, start + txt.count("\n")),
                    txt,
                    expr=raw(cond) or txt,
                    controls=controls,
                )
            )
            controls = (*controls, k)
        elif typ in DEFS:
            target = field(n, "left", "name", "declarator", "argument")
            if target is None and typ == "update_expression":
                target = next(iter(n.named_children), None)
            expr = field(n, "right", "value")
            steps.append(Step("definition", start, end, raw(n), raw(target), raw(expr), controls))
        elif typ in FACT_TYPES:
            steps.append(
                Step(
                    typ,
                    start,
                    end,
                    raw(n),
                    expr=" ".join(raw(v) for v in n.named_children if "comment" not in v.type),
                    controls=controls,
                )
            )
        elif typ in CALLS and n.parent and n.parent.type == "expression_statement":
            steps.append(Step("effect", start, end, raw(n), expr=raw(n), controls=controls))
        if typ in {
            "lambda",
            "lambda_expression",
            "goto_statement",
            "try_statement",
            "switch_statement",
            "with_statement",
        }:
            issues.append(typ)
        alternative = field(n, "alternative") if typ == "if_statement" else None
        for child in reversed(n.named_children):
            if "comment" in child.type:
                continue
            parents = controls
            if child == alternative:
                # A negative branch cannot inherit a positive comparison as its predicate.
                positive = steps[controls[-1]]
                parents = (*controls[:-1], len(steps))
                steps.append(
                    Step(
                        "guard",
                        positive.start,
                        positive.end,
                        positive.text,
                        expr="not (" + positive.expr + ")",
                        controls=controls[:-1],
                    )
                )
            todo.append((child, parents))
    if todo:
        issues.append("statement budget")
    if node.has_error:
        issues.append("parser recovered")
    return tuple(steps), tuple(dict.fromkeys(issues))


def functions(path, source):
    suffix = PurePosixPath(path).suffix[1:]
    lang = GRAMMARS.get(suffix, "cpp" if not suffix and "include/" in path else None)
    if not lang or len(source) > 192000:
        return []
    try:
        root = parser(lang).parse(source.encode()).root_node
    except (ImportError, TypeError, ValueError, RuntimeError):
        return []
    lines = source.split("\n")
    out = []
    stack = [root]
    seen = 0
    # Avoid giving known-library semantics to a file-local replacement.
    names = set(
        re.findall(
            r"\b(?:def|class|function|const|let|var|import)\s+(min|max|sum|len|sorted|reversed|Math|std)\b|\b(min|max|sum|len|sorted|reversed|Math|std)\s*=(?!=)",
            source,
        )
    )
    shadowed = frozenset(word for pair in names for word in pair if word)
    while stack and seen < 30000:
        n = stack.pop()
        seen += 1
        if n.type in FUNCTIONS:
            body = field(n, "body")
            name = raw(field(n, "name", "declarator")).split("(")[0].strip()
            if not name and n.parent:
                name = raw(field(n.parent, "name", "left"))
            if body and name and n.end_point.row - n.start_point.row <= 450:
                a, b = n.start_point.row, n.end_point.row
                steps, errors = function_steps(n, body)
                sig = n.text[: body.start_byte - n.start_byte].decode("utf8", "replace").strip()
                out.append(
                    Function(name, sig, a + 1, tuple(lines[a : b + 1]), steps, errors, shadowed)
                )
        stack.extend(reversed(n.named_children))
    return out
