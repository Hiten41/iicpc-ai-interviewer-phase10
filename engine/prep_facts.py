"""Static observations for the brief. A check describes its scope, never an author."""

import ast
import collections
import dataclasses
import re

from .evidence import clean, short, words
from .judge import atoms

TEST_FILE = re.compile(
    r"(?:^|/)(?:tests?|scripts?|bench|examples?|demo)(?:/|[._])|(?:^|/)test_|(?:Test|\.spec|\.test)\.",
    re.IGNORECASE,
)
COUNT = re.compile(
    r"\b(\d{1,6})\s+(?:(?:unit(?:\s+and\s+API)?|unittest|integration|API)\s+)?tests?\b",
    re.IGNORECASE,
)
RUN = re.compile(
    r"(?im)^(?:Ran\s+(\d{1,6})\s+tests?\b|#\s*tests\s+(\d{1,6})\b|(\d{1,6}) passed, (\d{1,6}) failed\b)"
)
CAUTION = re.compile(
    r"\b(?:no|without|instead of|never|not|removed|replaced|plan(?:ned)?|might|would|could|will|want|future|avoid\w*)\b",
    re.IGNORECASE,
)
LANG = {
    "py": "Python",
    "js": "JavaScript",
    "ts": "TypeScript",
    "java": "Java",
    "cpp": "C++",
    "cc": "C++",
    "c": "C",
    "go": "Go",
    "rs": "Rust",
    "rb": "Ruby",
    "sql": "SQL",
}
# Each tag connects a specific observed operation to a *narrow* review question.
CALLS = {
    "json.load": ("JSON", "reads JSON"),
    "json.loads": ("JSON", "decodes JSON"),
    "json.dump": ("JSON", "writes JSON"),
    "json.dumps": ("JSON", "encodes JSON"),
    "csv.reader": ("CSV", "opens a CSV reader"),
    "csv.DictReader": ("CSV", "opens a CSV dictionary reader"),
    "csv.writer": ("CSV", "opens a CSV writer"),
    "csv.DictWriter": ("CSV", "opens a CSV dictionary writer"),
    "sqlite3.connect": ("SQLite", "opens a SQLite connection"),
    "argparse.ArgumentParser": (
        "command[- ]line|CLI|argparse",
        "constructs a command-line argument parser",
    ),
    "http.server.HTTPServer": ("HTTP|REST", "constructs an HTTP server"),
    "http.server.ThreadingHTTPServer": ("HTTP|REST", "constructs a threaded HTTP server"),
    "random.Random": ("random", "constructs a random generator"),
    "hashlib.sha256": ("SHA[- ]?256", "calls the SHA-256 constructor"),
    "os.fsync": ("fsync|sync", "requests a file descriptor sync"),
}
STRUCTURE = (
    (
        r"\bCREATE\s+(?:UNIQUE\s+)?INDEX\b[^;]{1,120}\bON\s+\w+\s*\(\w+\s*,\s*\w+",
        "composite index",
        "declares a multi-column index",
    ),
    (
        r"\bCREATE\s+TABLE\b[^;]*?\bREFERENCES\s+\w+\s*\(",
        "foreign key",
        "declares a foreign-key reference",
    ),
    (r"\bstd::unordered_map\s*<", "hash map|unordered_map", "uses the std::unordered_map type"),
    (r"\bstd::list\s*<", "linked list", "uses the std::list type"),
    (r"\bstd::[io]?fstream\b", "files?|stream", "uses a file stream"),
    (
        r"\bprocess\.argv(?:\.slice\s*\(|\[)",
        "command[- ]line|CLI",
        "reads Node.js command-line arguments",
    ),
    (
        r"\b(?:window\.)?localStorage\b[^{};]{0,80}\{[^}]{1,300}\.setItem\s*\(",
        "browser|storage",
        "contains a local storage default and a setItem call",
    ),
    (
        r"\bnew\s+BigDecimal\s*\([^;]{0,130}\)\.movePointRight\s*\(\s*2\s*\)\.intValueExact\s*\(",
        "integer|money|amounts?",
        "scales a decimal by 100 and requires an exact integer result",
    ),
    (r"=\s*crc32\s*\(", "CRC-?32|checksums?", "computes a CRC32 value"),
    (r"\bfsync\s*\(\s*fileno\s*\(", "fsync|sync|durability", "requests a file descriptor sync"),
    (
        r"\b(?:public\s+)?static\s+void\s+main\s*\(\s*String\s*\[\]",
        "command[- ]line|CLI",
        "declares a Java program entry point",
    ),
    (
        r"\b(?:localStorage|sessionStorage)\.setItem\s*\(",
        "browser|storage",
        "writes a browser storage item",
    ),
    (
        r"\b(?:http|https|HttpServer)\.create(?:Server)?\s*\(",
        "REST|HTTP",
        "calls an HTTP server factory",
    ),
    (
        r"\b(?:ctx|context)\.(?:fillRect|drawImage|fillText)\s*\(",
        "canvas",
        "calls a canvas drawing method",
    ),
    (r"\bJSON\.stringify\s*\(", "JSON", "serializes JSON"),
    (r"\bJSON\.parse\s*\(", "JSON", "parses JSON"),
    (
        r"\b(?:Files\.readAllLines|new BufferedReader)\s*\(",
        "file|files",
        "opens a text reader or reads lines",
    ),
)
STRIP = re.compile(
    r"""//[^\n]*|/\*.*?(?:\*/|\Z)|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\x60[^\x60]*\x60""", re.DOTALL
)


@dataclasses.dataclass(frozen=True)
class Fact:
    tag: str
    text: str
    chunks: tuple
    count: int = 0
    complete: bool = True
    literal: str = ""

    @property
    def anchor(self):
        return self.chunks[0]

    def applies(self, text):
        return re.search(r"\b(?:" + self.tag + r")\b", text, re.IGNORECASE)


def _skip_count(node):
    """Require a value-error handler that counts and then advances the loop."""
    if not isinstance(node, ast.For) or not isinstance(node.target, ast.Name):
        return False
    block = node.body[-1]
    if not isinstance(block, ast.Try) or block.finalbody or block.orelse or len(block.body) != 1:
        return False
    if not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id.startswith(("parse", "decode"))
        and any(isinstance(a, ast.Name) and a.id == node.target.id for a in n.args)
        for n in ast.walk(block.body[0])
    ):
        return False
    for h in block.handlers:
        if not isinstance(h.type, ast.Name) or h.type.id != "ValueError":
            continue
        inc = h.body[0]
        return (
            isinstance(inc, ast.AugAssign)
            and isinstance(inc.op, ast.Add)
            and isinstance(inc.target, ast.Name)
            and isinstance(inc.value, ast.Constant)
            and inc.value.value == 1
            and (len(h.body) == 1 or len(h.body) == 2 and isinstance(h.body[1], ast.Continue))
        )
    return False


def observations(chunks):
    """Reassemble bounded sections once per file. Do not parse snippets as whole modules."""
    files = collections.defaultdict(list)
    for c in chunks:
        files[c.path].append(c)
    facts, tests = [], []
    concrete_tests = True
    seen_tests = set()
    for path, sections in files.items():
        anchors, lines = {}, {}
        for c in sections:
            for i, line in enumerate(c.original or c.text.splitlines(), c.start):
                if i <= c.end and i not in lines:
                    anchors[i], lines[i] = c, line
        if not lines or max(lines) > 50000:
            continue
        source = "\n".join(lines.get(i, "") for i in range(1, max(lines) + 1))
        if path.endswith(".py"):
            try:
                tree = ast.parse(source)
            except (SyntaxError, ValueError, MemoryError, RecursionError):
                continue
            imports = {}
            module_nodes = set(tree.body)
            rebound = {
                n.id
                for n in ast.walk(tree)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            } | {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
            for n in tree.body:
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    for a in n.names:
                        name = (
                            n.module + "." if isinstance(n, ast.ImportFrom) and n.module else ""
                        ) + a.name
                        imports[a.asname or a.name] = (name, anchors[n.lineno])
            for name in rebound:
                imports.pop(name, None)

            def resolve(expr, imports=imports):
                attrs = []
                while isinstance(expr, ast.Attribute):
                    attrs.append(expr.attr)
                    expr = expr.value
                if isinstance(expr, ast.Name) and expr.id in imports:
                    full, ref = imports[expr.id]
                    return ".".join([full, *reversed(attrs)]), ref
                return "", None

            for n in ast.walk(tree):
                if (
                    not hasattr(n, "lineno")
                    or n.lineno not in anchors
                    or not clean(lines[n.lineno])
                ):
                    continue
                c = anchors[n.lineno]
                if isinstance(n, ast.ClassDef) and n in module_nodes:
                    for base in n.bases:
                        name, imp = resolve(base)
                        if name in {
                            "http.server.HTTPServer",
                            "http.server.ThreadingHTTPServer",
                            "http.server.BaseHTTPRequestHandler",
                        } and not TEST_FILE.search(path):
                            facts.append(
                                Fact("HTTP|REST", f"{path} defines a subclass of {name}.", (c, imp))
                            )
                        if name == "unittest.TestCase":
                            for method in n.body:
                                if (
                                    isinstance(method, ast.FunctionDef)
                                    and method.name.startswith("test")
                                    and method.lineno in anchors
                                ):
                                    key = (path, n.name, method.name)
                                    check = any(
                                        isinstance(a, ast.Assert)
                                        or (
                                            isinstance(a, ast.Call)
                                            and isinstance(a.func, ast.Attribute)
                                            and a.func.attr.startswith("assert")
                                        )
                                        for a in ast.walk(method)
                                    )
                                    concrete_tests &= bool(
                                        check
                                        and key not in seen_tests
                                        and not method.decorator_list
                                    )
                                    seen_tests.add(key)
                                    tests.append((anchors[method.lineno], c, imp))
                if TEST_FILE.search(path):
                    continue
                if (
                    isinstance(n, ast.Assign)
                    and n in module_nodes
                    and len(n.targets) == 1
                    and isinstance(n.targets[0], ast.Name)
                    and isinstance(n.value, ast.Constant)
                    and type(n.value.value) in (int, float)
                ):
                    name = n.targets[0].id
                    if (
                        name.isupper()
                        and len(name) <= 60
                        and (type(n.value.value) is float or n.value.value.bit_length() <= 50)
                        and len(str(n.value.value)) <= 30
                    ):
                        facts.append(
                            Fact(
                                re.escape(name),
                                f"{name} is set to {n.value.value}.",
                                (c,),
                                literal=name,
                            )
                        )
                if isinstance(n, ast.Call):
                    name, imp = resolve(n.func)
                    if name in CALLS:
                        tag, desc = CALLS[name]
                        facts.append(Fact(tag, f"{path} {desc} via {name}.", (c, imp)))
                if _skip_count(n) and n.end_lineno <= c.end:
                    facts.append(
                        Fact(
                            "malformed|invalid|skipped|bad lines",
                            f"{path} handles ValueError in the parsing loop by incrementing a counter and advancing to the next item.",
                            (c,),
                        )
                    )
        elif not TEST_FILE.search(path):
            code = STRIP.sub(lambda m: "\n" * m[0].count("\n"), source)
            if path.endswith(".sql"):
                code = re.sub(r"--[^\n]*", "", code)
            for pattern, tag, desc in STRUCTURE:
                match = re.search(pattern, code, re.IGNORECASE if path.endswith(".sql") else 0)
                if match:
                    start = code.count("\n", 0, match.start()) + 1
                    end = start + match[0].count("\n")
                    if start in anchors and end in anchors:
                        facts.append(Fact(tag, f"{path} {desc}.", (anchors[start], anchors[end])))
    if tests:
        refs = {c.key: c for row in tests for c in row}
        facts.append(
            Fact(
                "tests?|unittest",
                f"The inspected Python classes define {len(tests)} test methods on unittest.TestCase subclasses.",
                tuple(refs.values())[:96],
                len(tests),
                len(refs) <= 96 and concrete_tests,
            )
        )
    return facts


def job_matches(repo, index, requirements, facts):
    if not repo:
        return []
    best = []
    for req, priority in requirements:
        testing = re.search(r"\b(?:testing|tests?|unittest|QA)\b", req, re.IGNORECASE)
        candidates = {}
        for c, score in index.find(req, 12, repo):
            factor = 0.4 if TEST_FILE.search(c.path) and not testing else 1
            candidates[c.key] = (score * factor, c)
        for f in facts:
            if f.applies(req):
                c = f.anchor
                base = candidates.get(c.key, (0, None))[0]
                candidates[c.key] = (max(base, 3.0), c)
        if candidates:
            score, c = max(candidates.values(), key=lambda x: x[0])
            best.append((score, req, c, priority))
    return sorted(best, key=lambda x: (x[3] != "must", -x[0], x[1]))


def overview(project, matches, facts, best):
    if not matches:
        return None, "No inspectable source section is available.", []
    query = " ".join(project["claims"])
    real = [c for c in matches if c.symbol and not TEST_FILE.search(c.path)]
    selected = []
    for f in sorted(
        (f for f in facts if not f.count and not f.literal), key=lambda f: not f.applies(query)
    ):
        if not selected or f.anchor.path != selected[0].path:
            selected.append(f.anchor)
        if len(selected) == 2:
            break
    if real:
        vocab = set(words(query))
        ranked = sorted(real, key=lambda c: -len(set(words(c.path + " " + c.symbol)) & vocab))
        for c in ranked:
            if len(selected) >= 2:
                break
            if all(s.path != c.path for s in selected):
                selected.append(c)
    if not selected:
        selected = [matches[0]]
    pieces = []
    refs = []
    for c in selected:
        f = next(
            (f for f in facts if f.anchor.key == c.key and not f.count and not f.literal), None
        )
        if f:
            pieces.append(f.text)
            refs.extend(s.ref for s in f.chunks if s.ref not in refs)
        else:
            language = LANG.get(c.path.split(".")[-1], "source")
            calls = [
                x
                for x in c.links
                if x not in {c.label, "if", "else", "for", "while", "switch", "return", "catch"}
                and clean(x)
            ]
            suffix = (
                " with calls to " + ", ".join(calls[:3]) if calls and c.path.endswith(".py") else ""
            )
            pieces.append(f"{c.path} contains {language} code around {c.label}{suffix}.")
            refs.append(c.ref)
    primary = (
        next((c for _, _, c, _ in best if c in real), None)
        or next((c for c in selected if c.symbol), None)
        or (real or selected)[0]
    )
    return primary, " ".join(pieces), refs


def review(claim, repo, index, facts, log, model):
    del model  # Resume verification uses reproducible source witnesses.
    refs = [{"type": "resume", "quote": short(claim, 280)}]
    checks, statements = [], []
    status = "unverifiable"
    count = COUNT.search(claim)
    test_fact = next((f for f in facts if f.count), None)
    test_only = re.fullmatch(
        r"(\d{1,6}) (?:unit|unittest) tests?(?: written with unittest| using unittest)?\.?",
        claim,
        re.IGNORECASE,
    )
    # Counts describe declarations or the supplied run. Neither measures coverage or authorship.
    if count and not CAUTION.search(claim[: count.start()]):
        runs = list(RUN.finditer(log))
        if len(runs) == 1:
            m = runs[0]
            seen = sum(int(v) for v in m.groups() if v)
            quote = {"type": "build", "repo": repo, "quote": m[0]}
            refs.append(quote)
            msg = f"The supplied run reports {seen} tests. The resume mentions {count[1]}."
            checks.append(
                {
                    "part": "Test total in the supplied run",
                    "status": "supported" if int(count[1]) == seen else "insufficient",
                    "source_fact": msg,
                    "signal": "run summary",
                    "evidence": [quote],
                }
            )
            statements.append({"text": msg, "evidence": [refs[0], quote]})
    matched = set()
    for f in facts:
        match = f.applies(claim)
        if f.tag == "JSON":
            if re.search(
                r"\b(?:repl(?:ies|y)|responses?|writ\w*|stor\w*|sav\w*|export\w*)\b",
                claim,
                re.IGNORECASE,
            ) and re.search("reads|decodes", f.text):
                continue
            if re.search(r"\b(?:read\w*|pars\w*|import\w*)\b", claim, re.IGNORECASE) and re.search(
                "writes|encodes", f.text
            ):
                continue
        if (
            not match
            or f.tag in matched
            or len(matched) >= 3
            or (f.literal and f.literal not in claim)
        ):
            continue
        if CAUTION.search(claim[max(0, match.start() - 20) : match.start()]):
            continue
        if f.count and (count and int(count[1]) != f.count or "%" in claim and not count):
            continue
        matched.add(f.tag)
        evidence = []
        for c in f.chunks:
            if c.ref not in evidence:
                evidence.append(c.ref)
            if c.ref not in refs:
                refs.append(c.ref)
        checks.append(
            {
                "part": f.text,
                "status": "supported",
                "source_fact": f.text,
                "signal": "structural source witness",
                "evidence": evidence,
            }
        )
        statements.append({"text": f.text, "evidence": evidence})
    if (
        test_only
        and test_fact
        and test_fact.tag in matched
        and test_fact.count == int(test_only[1])
        and test_fact.complete
    ):
        status = "verified"
    # Do not let a matched number or a plausible similarity score certify a longer assertion.
    literal = re.fullmatch(
        r"([A-Z_][A-Z_0-9]*)\s*(?:is|=|:|equals|defaults? to)\s*(\d{1,15}(?:\.\d{1,10})?)\.?", claim
    )
    if literal:
        bindings = [f for f in facts if f.literal == literal[1]]
        if len(bindings) == 1 and bindings[0].anchor.ref in refs:
            value = bindings[0].text.split(" is set to ")[1][:-1]
            status = "verified" if float(value) == float(literal[2]) else "contradicted"
            checks = [
                {
                    "part": claim,
                    "status": "supported" if status == "verified" else "contradicted",
                    "source_fact": bindings[0].text,
                    "signal": "named module literal",
                }
            ]
    if status == "unverifiable":
        checks.extend(
            {
                "part": atom,
                "status": "insufficient",
                "source_fact": "",
                "signal": "remaining scope needs independent evidence",
            }
            for atom in atoms(claim)
        )
        if not matched and repo:
            # A navigation hint for the interview is not a supporting check.
            for c, _ in index.find(claim, 4, repo):
                if len(set(words(claim)) & set(words(c.path + " " + c.text))) >= 2:
                    refs.append(c.ref)
                    break
    return {"claim": claim, "status": status, "evidence": refs, "checks": checks}, statements
