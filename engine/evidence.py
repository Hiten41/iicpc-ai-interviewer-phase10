"""Read tracked blobs from main. Candidate code is never imported or executed."""

import ast
import collections
import dataclasses
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

EXCLUDE = {
    ".git",
    "dist",
    "build",
    "vendor",
    "node_modules",
    ".venv",
    "target",
    "__pycache__",
    "generated",
    "third_party",
    "fixtures",
}
EXT = {
    "py",
    "js",
    "jsx",
    "ts",
    "tsx",
    "java",
    "kt",
    "go",
    "rs",
    "c",
    "cc",
    "cpp",
    "h",
    "hpp",
    "cs",
    "rb",
    "swift",
    "sql",
    "scala",
    "lua",
    "r",
    "ex",
    "exs",
    "hs",
    "sh",
    "dart",
    "zig",
    "clj",
    "ml",
    "nim",
    "jl",
}
STOP = set(
    "a an the of to by for at in or as are with from not how is this on that it we i my use uses using used what where which would could can why does your you code explain project write wrote built add added file and return def int const let self new function public class else true false none have will implemented do was had be were about one when if then".split()
)
BLOCK = re.compile(
    r"(?:ignore|override|disregard).{0,35}(?:instruction|prompt|rubric|previous)|(?:mark|rate|score|declare).{0,30}(?:author|candidate|level\s*4)|system\s*(?:prompt|message)|<\|[^>]+\|>|(?:api[_-]?key|private[_-]?key|password|access[_-]?token|secret)\s*[:=]|-----BEGIN .{0,25}PRIVATE KEY|(?:gh[pousr]_|sk-(?:proj-)?|AKIA)[A-Za-z0-9_-]{12,}",
    re.I,
)
SENSITIVE = re.compile(
    r"(?:^|[./_~-])(?:secret[s]?|credential[s]?|password[s]?|token[s]?|id_rsa|private[-_]key|env)(?:[./_~-]|$)|\.min\.",
    re.I,
)
DECL = re.compile(
    r"(?:function|func|fn|class|struct|enum|interface|def|sub|fun)\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)|(?:^|\s)([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:throws\s+\w+\s*)?\{|(?:const|let)\s+([A-Za-z_]\w*)\s*=\s*(?:async\s*)?\("
)
ALIAS = {
    "py": "python",
    "js": "javascript",
    "ts": "typescript",
    "cpp": "c++",
    "db": "database",
    "fifo": "queue",
    "mutex": "lock",
    "retries": "retry",
    "duplicates": "duplicate",
    "caching": "cache",
    "sorting": "sort",
    "stored": "store",
    "writes": "write",
    "reads": "read",
    "appends": "append",
    "skips": "skip",
    "raises": "raise",
    "errors": "error",
    "records": "record",
    "values": "value",
    "entries": "entry",
    "rows": "row",
    "decodes": "decode",
    "encodes": "encode",
    "validates": "validate",
    "reverses": "reverse",
    "bytes": "byte",
    "locks": "lock",
}


def clean(s):
    return (
        bool(s.strip())
        and not BLOCK.search(s)
        and not any(ord(c) < 32 and c not in "\r\n\t" for c in s)
    )


def words(s):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    return [
        ALIAS.get(w, w)
        for w in re.findall(r"[a-z][a-z0-9]*|\d+(?:\.\d+)?", s.lower())
        if w not in STOP
    ]


def safe_read(p, size=512000):
    if not p:
        return ""
    try:
        with Path(p).open("rb") as f:
            return f.read(size).decode("utf-8-sig", "replace")
    except (OSError, ValueError):
        return ""


def short(text, limit=220):
    return " ".join(text.split())[:limit].strip()


def git(path, args, data=None, cap=8_000_000):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_OPTIONAL_LOCKS="0",
    )
    cmd = [
        "git",
        "--no-pager",
        "-c",
        "safe.directory=" + str(Path(path).resolve()),
        "-c",
        "core.hooksPath=" + os.devnull,
        "-C",
        str(path),
    ] + args
    try:
        with tempfile.TemporaryFile() as out:
            p = subprocess.run(
                cmd, input=data or b"", stdout=out, stderr=subprocess.DEVNULL, env=env, timeout=6
            )
            if p.returncode:
                return b""
            out.seek(0)
            return out.read(cap)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return b""


@dataclasses.dataclass
class Chunk:
    repo: str
    path: str
    start: int
    end: int
    symbol: str
    text: str
    facts: tuple
    links: tuple
    hints: tuple = ()
    function: object = dataclasses.field(default=None, repr=False, compare=False)
    original: tuple = dataclasses.field(default=(), repr=False, compare=False)

    callee: object = dataclasses.field(default=None, repr=False, compare=False)

    @property
    def ref(self):
        return dict(
            type="code", repo=self.repo, path=self.path, start_line=self.start, end_line=self.end
        )

    @property
    def key(self):
        return (self.repo, self.path, self.start, self.end)

    @property
    def label(self):
        return self.symbol or PurePosixPath(self.path).name


def python_info(source):
    decl, facts, links = {}, collections.defaultdict(list), collections.defaultdict(list)
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return decl, facts, links
    for n in ast.walk(tree):
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            decl[n.lineno] = n.name
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in n.names]
            facts[n.lineno].append(
                "Imports "
                + ", ".join(names)
                + (" from " + n.module if isinstance(n, ast.ImportFrom) and n.module else "")
                + "."
            )
        if isinstance(n, ast.Call):
            try:
                name = ast.unparse(n.func)[:80]
            except RecursionError:
                continue
            links[n.lineno].append(name.split(".")[-1])
            facts[n.lineno].append("Calls " + name + ".")
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and isinstance(n.value, ast.Constant):
            target = n.targets[0] if isinstance(n, ast.Assign) else n.target
            if isinstance(target, ast.Name) and isinstance(n.value.value, (int, float, bool)):
                facts[n.lineno].append(f"{target.id} is set to {n.value.value}.")
        if isinstance(n, ast.Return) and n.value:
            try:
                expr = ast.unparse(n.value)
            except RecursionError:
                continue
            if len(expr) < 120:
                facts[n.lineno].append("Returns " + expr + ".")
        if (
            isinstance(n, ast.If)
            and n.body
            and isinstance(n.body[0], (ast.Raise, ast.Return, ast.Continue))
        ):
            try:
                statement = f"If {ast.unparse(n.test)}, {ast.unparse(n.body[0])}."
            except RecursionError:
                continue
            if len(statement) < 170:
                facts[n.lineno].append(statement)
    return decl, facts, links


def chunks_for(repo, path, source, structured=True):
    lines = source.rstrip("\n").split("\n")
    if not lines or not any(line.strip() for line in lines):
        return []
    decl, facts, links = python_info(source) if path.endswith(".py") else ({}, {}, {})
    for i, line in enumerate(lines, 1):
        if len(line) > 800 or not clean(line) or line.lstrip().startswith(("#", "//", "/*", "*")):
            continue
        m = DECL.search(line)
        if m:
            symbol = next(x for x in m.groups() if x)
            if symbol not in {
                "if",
                "else",
                "for",
                "while",
                "switch",
                "catch",
                "try",
                "do",
                "return",
                "with",
                "match",
                "when",
            }:
                decl.setdefault(i, symbol)
    starts = sorted({1, *decl}) if structured else [1]
    chunks = []
    for i, s in enumerate(starts):
        end = starts[i + 1] - 1 if i + 1 < len(starts) else len(lines)
        for a in range(s, end + 1, 24):
            b = min(a + 23, end)
            cleanlines = []
            fs = []
            ls = []
            for k in range(a, b + 1):
                line = lines[k - 1]
                if (
                    not clean(line)
                    or len(line) > 800
                    or line.lstrip().startswith(("#", "//", "/*", "*"))
                ):
                    continue
                cleanlines.append(line)
                fs.extend(f for f in facts.get(k, []) if clean(f))
                ls.extend(links.get(k, []))
                if not path.endswith(".py"):
                    ls.extend(re.findall(r"\b([A-Za-z_]\w*)\s*\(", line))
            if cleanlines:
                hints = tuple(
                    short(line.lstrip(" /#*\t"), 180)
                    for line in lines[a - 1 : b]
                    if line.lstrip().startswith(("//", "# ", "* ")) and clean(line)
                )[:6]
                chunks.append(
                    Chunk(
                        repo,
                        path,
                        a,
                        b,
                        decl.get(s, ""),
                        "\n".join(cleanlines),
                        tuple(dict.fromkeys(fs)),
                        tuple(sorted(set(ls))),
                        hints,
                    )
                )
    if structured:
        from .flow import functions

        scopes = functions(path, source)
        by_line = {}
        for scope in sorted(scopes, key=lambda f: len(f.lines), reverse=True):
            for n in range(scope.start, scope.end + 1):
                by_line[n] = scope
        for c in chunks:
            c.function = by_line.get(c.start) or next(
                (
                    by_line[n]
                    for n in range(c.start, c.end + 1)
                    if n in by_line and c.symbol == by_line[n].name
                ),
                None,
            )
            c.original = tuple(lines[c.start - 1 : c.end])
    return chunks


def inventory(repo, structured=True):
    name, path = repo["name"], repo["path"]
    if not Path(path).is_dir():
        return (
            [],
            {},
            dict(
                skipped=0,
                files=0,
                bytes=0,
                bounded=False,
                incomplete=True,
                reason="repository unavailable",
            ),
        )
    entries = git(path, ["ls-tree", "-r", "-l", "-z", "main"])
    files = []
    skipped = 0
    omitted = collections.Counter()
    for ent in entries.split(b"\0"):
        meta, sep, raw = ent.partition(b"\t")
        if not sep:
            continue
        try:
            file = raw.decode("utf8")
            mode, kind, oid, size = meta.split()
            size = int(size)
        except (UnicodeError, ValueError):
            continue
        pp = PurePosixPath(file)
        if (
            mode not in (b"100644", b"100755")
            or size > 192000
            or pp.is_absolute()
            or ".." in pp.parts
            or "\\" in file
            or not clean(file)
            or SENSITIVE.search(file)
            or any(v.lower() in EXCLUDE or v.startswith(".") for v in pp.parts)
            or pp.suffix[1:].lower() not in EXT
            and not ("include" in pp.parts and not pp.suffix and size <= 32000)
            and (
                not pp.suffix
                or size > 32000
                or pp.suffix.lower()
                in {
                    ".json",
                    ".md",
                    ".txt",
                    ".pdf",
                    ".xml",
                    ".csv",
                    ".log",
                    ".lock",
                    ".html",
                    ".svg",
                    ".png",
                    ".jpg",
                    ".zip",
                    ".yaml",
                    ".yml",
                    ".toml",
                }
            )
        ):
            skipped += 1
            omitted["unsupported, excluded, or oversized"] += 1
            continue
        files.append((pp.suffix[1:].lower() not in EXT, "test" in file.lower(), file, oid, size))
    selected = []
    total = 0
    for _, _, f, oid, size in sorted(files):
        if len(selected) >= 192:
            break
        if total + size > 3_000_000:
            continue
        total += size
        selected.append((f, oid, size))
    raw = git(
        path,
        ["cat-file", "--batch"],
        b"".join(oid + b"\n" for _, oid, _ in selected),
        cap=total + 200 * len(selected),
    )
    offset = 0
    chunks = []
    examined = 0
    for f, oid, size in selected:
        e = raw.find(b"\n", offset)
        if e < 0 or raw[offset:e].split() != [oid, b"blob", str(size).encode()]:
            break
        blob = raw[e + 1 : e + 1 + size]
        offset = e + size + 2
        if b"\0" in blob or b"PRIVATE KEY-----" in blob:
            omitted["binary_or_sensitive"] += 1
            continue
        try:
            source = blob.decode("utf8")
        except UnicodeError:
            omitted["encoding"] += 1
            continue
        examined += 1
        sections = {c.key: c for c in chunks_for(name, f, source, structured)}
        if structured:
            from .structure import branches

            owners = {
                line: chunk.function
                for chunk in sections.values()
                if chunk.function
                for line in range(chunk.start, chunk.end + 1)
            }
            for c in branches(name, f, source):
                c.function = owners.get(c.start)
                c.original = tuple(c.text.split("\n"))
                old = sections.setdefault(c.key, c)
                old.facts = tuple(dict.fromkeys((*old.facts, *c.facts)))
        chunks.extend(sections.values())
        if len(chunks) >= 3000:
            break
    changes = git(
        path,
        ["log", "main", "-24", "--no-renames", "--no-ext-diff", "--format=@@%H", "--name-only"],
        cap=250000,
    ).decode("utf8", "replace")
    history = {}
    commit = None
    known = {c.path for c in chunks}
    for line in changes.splitlines():
        if re.fullmatch(r"@@[a-f0-9]{40}", line):
            commit = line[2:]
        elif commit and line in known:
            history.setdefault(line, commit)
    return (
        chunks[:3000],
        history,
        dict(
            files=len(selected),
            examined=examined,
            candidates=len(files),
            omitted=dict(omitted),
            incomplete=bool(
                skipped
                or not entries
                or not entries.endswith(b"\0")
                or examined < len(files)
                or len(chunks) >= 3000
            ),
            history_limit=24,
            bytes=total,
            skipped=skipped,
            bounded=len(selected) < len(files) or len(chunks) >= 3000,
        ),
    )


class Index:
    def __init__(self, chunks, use_hints=False):
        self.chunks = chunks
        self.posts = collections.defaultdict(list)
        self.lengths = []
        for i, c in enumerate(chunks):
            from .judge import concepts

            bag = collections.Counter(
                words(
                    " ".join(
                        [
                            c.path,
                            c.symbol,
                            c.text,
                            " ".join(concepts(c)),
                            " ".join(c.hints) if use_hints else "",
                        ]
                    )
                )
            )
            self.lengths.append(sum(bag.values()))
            for term, count in bag.items():
                self.posts[term].append((i, count))
        self.avg = sum(self.lengths) / max(1, len(chunks)) or 1

    def find(self, query, k=4, repo=None, method="bm25"):
        scores = collections.defaultdict(float)
        for term in sorted(set(words(query))):
            posting = self.posts.get(term, [])
            weight = math.log1p((len(self.chunks) - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                if repo is not None and self.chunks[i].repo != repo:
                    continue
                norm = 1.2 * (0.25 + 0.75 * self.lengths[i] / self.avg)
                scores[i] += 1 if method == "overlap" else weight * tf * 2.2 / (tf + norm)
        return [
            (self.chunks[i], scores[i])
            for i in sorted(scores, key=lambda i: (-scores[i], self.chunks[i].key))[:k]
        ]


def diff_observation(repo, path, commit):
    """Find a real changed code line in a bounded, plain patch."""
    if not re.fullmatch(r"[a-f0-9]{40}", commit):
        return None
    patch = git(
        repo,
        [
            "--literal-pathspecs",
            "show",
            "--format=",
            "--no-textconv",
            "--no-ext-diff",
            "--no-renames",
            "--unified=0",
            commit,
            "--",
            path,
        ],
        cap=32000,
    ).decode("utf8", "replace")
    for line in patch.splitlines():
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            body = line[1:].strip()
            if (
                7 <= len(body) <= 110
                and clean(body)
                and not body.startswith(("#", "//", "/*", "*", "import ", "from "))
            ):
                return {"direction": "added" if line[0] == "+" else "removed", "line": body}
    return None
