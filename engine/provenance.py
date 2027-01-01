"""Validate proposed references against the current interview snapshot."""


def normalize(text):
    return " ".join(text.split())


class Ledger:
    def __init__(self, chunks, history, resume, job, builds):
        self.code = {c.key: c for c in chunks}
        self.sources = {}
        for c in chunks:
            if c.original:
                bucket = self.sources.setdefault((c.repo, c.path), {})
                bucket.update(enumerate(c.original, c.start))
            f = c.function
            if f:
                bucket = self.sources.setdefault((c.repo, c.path), {})
                if f.start not in bucket or f.end not in bucket:
                    bucket.update(enumerate(f.lines, f.start))
        self.commits = {
            (repo, sha) for repo, changes in history.items() for sha in changes.values()
        }
        self.resume = normalize(resume)
        self.job = normalize(job)
        self.builds = {
            repo: tuple(normalize(text) for text in logs) for repo, logs in builds.items()
        }
        self.answers = []

    def permits(self, ref):
        kind = ref.get("type")
        q = normalize(ref.get("quote", ""))
        if kind == "code":
            c = self.code.get(
                (ref.get("repo"), ref.get("path"), ref.get("start_line"), ref.get("end_line"))
            )
            a, b = ref.get("start_line"), ref.get("end_line")
            if type(a) is not int or type(b) is not int or a < 1 or b < a:
                return False
            if c and (not q or q in normalize(c.text)):
                return True
            lines = self.sources.get((ref.get("repo"), ref.get("path")), {})
            if b - a >= 450 or any(n not in lines for n in range(a, b + 1)):
                return False
            return not q or q in normalize(" ".join(lines[n] for n in range(a, b + 1)))
        if kind == "commit":
            return (ref.get("repo"), ref.get("commit")) in self.commits
        if kind == "answer":
            n = ref.get("turn")
            return (
                type(n) is int
                and 1 <= n <= len(self.answers)
                and bool(q)
                and q in self.answers[n - 1]
            )
        if kind in ("resume", "job_description"):
            return bool(q) and q in (self.resume if kind == "resume" else self.job)
        if kind == "build":
            return ref.get("repo") in self.builds and (
                not q or any(q in log for log in self.builds[ref["repo"]])
            )
        return False
