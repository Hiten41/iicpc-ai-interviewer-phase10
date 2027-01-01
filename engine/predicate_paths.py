"""Bounded concrete interpretation of a small Python subset. No host state or dynamic dispatch."""

import ast
import operator
import math
from dataclasses import dataclass


class Unknown(Exception):
    pass


class Fault(Exception):
    pass


class Return(Exception):
    pass


@dataclass(frozen=True)
class Temporal:
    kind: str
    zone: object
    hour: int | None = None

    def data(self):
        return vars(self)


def safe(x, depth=0):
    if depth > 4:
        raise Unknown
    if (
        x is None
        or type(x) is bool
        or type(x) is float
        and math.isfinite(x)
        or type(x) is int
        and x.bit_length() < 128
        or type(x) in (str, bytes)
        and len(x) <= 512
    ):
        return x
    if type(x) in (tuple, list, dict) and len(x) <= 32:
        for v in x:
            safe(v, depth + 1)
            if type(x) is dict:
                safe(x[v], depth + 1)
        return x
    raise Unknown


def show(x):
    if type(x) is Temporal:
        return x.data()
    if type(x) is bytes:
        return repr(x)
    return x


OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def compare(op, a, b):
    safe(a)
    safe(b)
    if isinstance(op, (ast.Is, ast.IsNot)):
        if a is not None and b is not None and type(a) is not bool and type(b) is not bool:
            raise Unknown
        return (a is b) != isinstance(op, ast.IsNot)
    if type(op) not in OPS:
        raise Unknown
    try:
        return OPS[type(op)](a, b)
    except TypeError:
        raise Fault("TypeError") from None


class Path:
    def __init__(self, params, environment, calls, modules):
        self.locals = {k: safe(v) for k, v in (params or {}).items()}
        self.env = environment
        self.calls = calls or {}
        self.modules = modules or {}
        self.steps = 512
        self.events = []
        self.branches = []
        self.line = None

    def step(self, node):
        self.steps -= 1
        if self.steps < 0:
            raise Unknown
        self.line = node.lineno

    def test(self, n):
        value = bool(safe(self.expr(n)))
        op = getattr(n, "op", None)
        self.branches.append(
            dict(
                predicate=ast.unparse(n),
                operator=type(op).__name__.lower()
                if op
                else [type(o).__name__ for o in n.ops]
                if isinstance(n, ast.Compare)
                else "truth",
                operands=[
                    ast.unparse(v) for v in ast.iter_child_nodes(n) if isinstance(v, ast.expr)
                ],
                lines=[n.lineno, n.end_lineno],
                taken=value,
            )
        )
        return value

    def expr(self, n):
        self.step(n)
        if isinstance(n, ast.Name):
            if n.id not in self.locals:
                raise Unknown
            return self.locals[n.id]
        if isinstance(n, ast.Constant):
            return safe(n.value)
        if isinstance(n, (ast.Tuple, ast.List)):
            seq = [self.expr(v) for v in n.elts]
            return safe(tuple(seq) if isinstance(n, ast.Tuple) else seq)
        if isinstance(n, ast.UnaryOp):
            x = safe(self.expr(n.operand))
            if isinstance(n.op, ast.Not):
                return not x
            if isinstance(n.op, ast.USub) and type(x) in (int, float):
                return -x
        if isinstance(n, ast.BoolOp):
            for i, child in enumerate(n.values):
                v = self.expr(child)
                if i == len(n.values) - 1 or bool(safe(v)) == isinstance(n.op, ast.Or):
                    return v
        if isinstance(n, ast.Compare):
            last = self.expr(n.left)
            for op, child in zip(n.ops, n.comparators):
                v = self.expr(child)
                if not compare(op, last, v):
                    return False
                last = v
            return True
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)):
            a, b = self.expr(n.left), self.expr(n.right)
            if type(a) in (int, float) and type(b) in (int, float):
                if isinstance(n.op, ast.Mult):
                    return safe(a * b)
                return safe(a + b if isinstance(n.op, ast.Add) else a - b)
        if isinstance(n, ast.IfExp):
            return self.expr(n.body if self.test(n.test) else n.orelse)
        if isinstance(n, ast.Subscript):
            obj = safe(self.expr(n.value))
            key = safe(self.expr(n.slice))
            if type(obj) in (tuple, list, dict, str, bytes):
                try:
                    return obj[key]
                except (IndexError, KeyError, TypeError) as e:
                    raise Fault(type(e).__name__) from None
        if isinstance(n, ast.Call):
            name = ast.unparse(n.func)
            if any(k.arg is None for k in n.keywords):
                raise Unknown
            owner = None
            if (
                isinstance(n.func, ast.Attribute)
                and n.func.attr in ("date", "strip", "decode")
                and name not in self.calls
            ):
                owner = self.expr(n.func.value)
                if n.func.attr == "decode" and type(owner) is str:
                    self.events.append(dict(attempt=name, line=n.lineno, failure="AttributeError"))
                    raise Fault("AttributeError")
            args = [self.expr(a) for a in n.args]
            kw = {k.arg: self.expr(k.value) for k in n.keywords}
            self.events.append(
                dict(
                    call=name,
                    line=n.lineno,
                    args=list(map(show, args)),
                    keywords={k: show(v) for k, v in kw.items()},
                )
            )
            if name in self.calls and not args and not kw:
                return safe(self.calls[name])
            if (
                name in ("os.getenv", "os.environ.get")
                and self.env is not None
                and len(args) in (1, 2)
                and type(args[0]) is str
                and not kw
            ):
                return safe(self.env.get(args[0], args[1] if len(args) == 2 else None))
            if name == "abs" and len(args) == 1 and type(args[0]) in (int, float) and not kw:
                return abs(args[0])
            if name == "datetime.now" and not (kw.keys() - {"tz"}) and len(args) + len(kw) <= 1:
                return Temporal("now", safe(args[0] if args else kw.get("tz")))
            if (
                name == "time"
                and len(args) == 1
                and type(args[0]) is int
                and 0 <= args[0] <= 23
                and not (kw.keys() - {"tzinfo"})
            ):
                return Temporal("time", safe(kw.get("tzinfo")), args[0])
            if (
                name == "datetime.combine"
                and not kw
                and len(args) == 2
                and all(type(v) is Temporal for v in args)
                and (args[0].kind, args[1].kind) == ("date", "time")
            ):
                return dict(day_zone=args[0].zone, zone=args[1].zone, hour=args[1].hour)
            if not args and not kw and isinstance(n.func, ast.Attribute):
                if type(owner) is Temporal and owner.kind == "now" and n.func.attr == "date":
                    return Temporal("date", owner.zone)
                if type(owner) is str and n.func.attr == "strip":
                    return owner.strip()
                if type(owner) is bytes and n.func.attr == "decode":
                    try:
                        return owner.decode("utf8")
                    except UnicodeDecodeError:
                        raise Fault("UnicodeDecodeError") from None
        raise Unknown

    def block(self, nodes):
        for n in nodes:
            self.step(n)
            if (
                isinstance(n, ast.Pass)
                or isinstance(n, ast.Expr)
                and isinstance(n.value, ast.Constant)
            ):
                continue
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                if n.value is None:
                    raise Unknown
                value = self.expr(n.value)
                for target in targets:
                    if not isinstance(target, ast.Name):
                        raise Unknown
                    self.locals[target.id] = value
                    self.events.append(dict(assign=target.id, value=show(value), line=n.lineno))
            elif isinstance(n, ast.Expr):
                self.expr(n.value)
            elif isinstance(n, ast.If):
                self.block(n.body if self.test(n.test) else n.orelse)
            elif isinstance(n, ast.Return):
                v = self.expr(n.value) if n.value else None
                self.line = n.lineno
                raise Return(v)
            elif isinstance(n, ast.Raise):
                if n.cause and not (isinstance(n.cause, ast.Constant) and n.cause.value is None):
                    raise Unknown
                cls = n.exc
                if isinstance(cls, ast.Call):
                    if cls.keywords:
                        raise Unknown
                    for arg in cls.args:
                        self.expr(arg)
                    cls = cls.func
                if not isinstance(cls, ast.Name) or cls.id not in (
                    "TypeError",
                    "ValueError",
                    "AttributeError",
                    "KeyError",
                    "IndexError",
                    "RuntimeError",
                    "ImportError",
                ):
                    raise Unknown
                self.line = n.lineno
                raise Fault(cls.id)
            elif isinstance(n, ast.Try) and not n.finalbody:
                try:
                    self.block(n.body)
                except Fault as e:
                    for h in n.handlers:
                        if h.name:
                            raise Unknown
                        kinds = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
                        if not all(k is None or isinstance(k, ast.Name) for k in kinds):
                            raise Unknown
                        if any(
                            k is None or k.id in (e.args[0], "Exception", "BaseException")
                            for k in kinds
                        ):
                            self.events.append(dict(caught=e.args[0], line=h.lineno))
                            self.block(h.body)
                            break
                        if e.args[0] == "UnicodeDecodeError":
                            raise Unknown
                        if any(
                            k.id
                            not in (
                                "AttributeError",
                                "ValueError",
                                "KeyError",
                                "IndexError",
                                "TypeError",
                                "ImportError",
                                "RuntimeError",
                            )
                            for k in kinds
                        ):
                            raise Unknown
                    else:
                        raise
                else:
                    self.block(n.orelse)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for alias in n.names:
                    mod = n.module if isinstance(n, ast.ImportFrom) else alias.name
                    if mod not in self.modules:
                        raise Unknown
                    if not self.modules[mod]:
                        raise Fault("ImportError")
                    self.events.append(dict(imported=alias.name, line=n.lineno))
            else:
                raise Unknown


def trace(fn, params=None, environment=None, calls=None, modules=None):
    """Inputs are literal bindings. A missing environment is unknown, {} is explicitly empty."""
    try:
        p = Path(params, environment, calls, modules)
    except Unknown:
        return {
            "status": "UNKNOWN",
            "return": None,
            "exception": None,
            "branches": [],
            "effects": [],
            "terminal_line": None,
        }
    result = {
        "status": "resolved",
        "return": None,
        "exception": None,
        "branches": p.branches,
        "effects": p.events,
    }
    try:
        if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
            raise Unknown
        p.block(fn.body)
    except Return as r:
        result["return"] = show(r.args[0])
    except Fault as e:
        result["exception"] = e.args[0]
    except (Unknown, RecursionError, OverflowError, TypeError, ValueError):
        result["status"] = "UNKNOWN"
    result["terminal_line"] = p.line
    return result


def branch_table(traces):
    """Summarize only witnessed paths. A table is not a universal proof."""
    table = {}
    for i, t in enumerate(traces):
        for b in t["branches"]:
            k = (b["lines"][0], b["predicate"])
            entry = table.setdefault(
                k,
                {
                    **{a: v for a, v in b.items() if a != "taken"},
                    "true_branch": [],
                    "false_branch": [],
                },
            )
            entry["true_branch" if b["taken"] else "false_branch"].append(
                {
                    "trace": i,
                    **{
                        a: t[a]
                        for a in ("status", "return", "exception", "terminal_line", "effects")
                    },
                }
            )
    for entry in table.values():
        entry["status"] = (
            "resolved"
            if all(
                entry[s] and all(v["status"] == "resolved" for v in entry[s])
                for s in ("true_branch", "false_branch")
            )
            else "UNKNOWN"
        )
    return list(table.values())
