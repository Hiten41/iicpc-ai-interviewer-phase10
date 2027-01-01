import re

from .evidence import clean, safe_read, short
from .prep_facts import job_matches, observations, overview, review

BULLET = re.compile(r"^(?:[-*+\u2022\u25aa\u2013\u2014]|\d+[.)])\s+")
URL = re.compile(r"https?://[^\s)>\]]+", re.IGNORECASE)
PROJECTS = re.compile(
    r"(?:(?:selected|technical|personal|academic|key|recent|side|open[- ]source|software|engineering|notable)\s+)*"
    r"(?:projects?|project experience|portfolio|selected work|work samples)",
    re.IGNORECASE,
)
END = re.compile(
    r"(?:(?:technical|professional|work|relevant|additional|other|extracurricular|academic)\s+)*"
    r"(?:education|skills|activities|achievements|experience|awards|certifications|interests|"
    r"publications|languages|references|leadership|internships|employment|volunteering|summary|honors)",
    re.IGNORECASE,
)


def slug(s):
    return re.sub(r"[\W_]", "", s.casefold())


def link(s):
    return re.split("[?#]", s, maxsplit=1)[0].rstrip("/.").removesuffix(".git")


def extract_projects(resume, repos):
    keyed = {link(r["url"]): r["name"] for r in repos if r.get("url")}
    names = {}
    for r in repos:
        key = slug(r["name"])
        names[key] = r["name"] if key not in names else None
    projects, by_repo = [], {}
    current = None
    section = False
    wrapped = False
    for raw in resume.splitlines():
        line = raw.strip()
        if not clean(line):
            wrapped = False
            continue
        label = line.strip("#* :")
        if PROJECTS.fullmatch(label) and not BULLET.match(line):
            section, current, wrapped = True, None, False
            continue
        if END.fullmatch(label) and not BULLET.match(line):
            section, current, wrapped = False, None, False
            continue
        url = URL.search(line)
        address = link(url[0]) if url else ""
        body = BULLET.sub("", line)
        prefix = body.split(url[0], 1)[0] if url else body
        title = re.split(r"\s+(?:[-\u2013\u2014|]|\()", prefix.strip("[]()#*: |"), maxsplit=1)[
            0
        ].strip("* ")
        repo = keyed.get(address) if address else names.get(slug(title))
        if not section and (not repo or not address):
            continue
        if repo:
            section = True
        if (
            address
            and current
            and not current["claims"]
            and (not title or title.lower() in {"repo", "repository", "source", "github", "code"})
        ):
            current["repo"] = repo
            wrapped = False
            continue
        if current and BULLET.match(line) and not repo and not line.startswith(("- [", "* [")):
            current["claims"].append(body)
            wrapped = True
        elif (
            current
            and wrapped
            and not url
            and not repo
            and not line.startswith(("#", "**"))
            and (raw[:1].isspace() or line[0].islower() or len(line.split()) > 6)
        ):
            current["claims"][-1] += " " + line
        elif (
            current
            and not repo
            and not url
            and not line.startswith(("#", "**"))
            and (len(line.split()) > 8 or line.endswith((".", "!")))
        ):
            current["claims"].append(line)
            wrapped = True
        else:
            name = title or repo or address.rsplit("/", 1)[-1] or "Unlinked project"
            current = {"name": short(name, 100), "repo": repo, "claims": []}
            projects.append(current)
            wrapped = False
    projects.extend({"name": r["name"], "repo": r["name"], "claims": []} for r in repos)
    merged, labels = [], set()
    for item in projects:
        repo, name = item["repo"], item["name"]
        if repo and repo in by_repo:
            by_repo[repo]["claims"].extend(item["claims"])
            continue
        suffix = 2
        while item["name"].casefold() in labels:
            item["name"] = f"{name} ({suffix})"
            suffix += 1
        labels.add(item["name"].casefold())
        merged.append(item)
        if repo:
            by_repo[repo] = item
    return merged


REQUIRED = re.compile(
    r"(?:(?:minimum|basic|required|essential|technical|core|key|job)\s+)*"
    r"(?:requirements?|qualifications?|skills|must[- ]haves?|what you.ll need|what you bring|"
    r"what we.re looking for|you should have|required|essentials?)",
    re.IGNORECASE,
)
OPTIONAL = re.compile(
    r"(?:nice[- ]to[- ]haves?|preferred|optional|good[- ]to[- ]haves?|bonus|desirable)"
    r"(?: (?:requirements?|skills|qualifications?|points))?",
    re.IGNORECASE,
)
OTHER = re.compile(
    r"(?:benefits.*|perks.*|what we offer|how to apply|about.*|salary.*|compensation.*|"
    r"(?:key |job )?responsibilities|what you.ll do|duties|our offer|application.*|equal opportunity.*)",
    re.IGNORECASE,
)


def requirements(text):
    groups, fallback = [], []
    priority, current, blocked = None, None, False
    for raw in text.splitlines():
        line = raw.strip()
        if not clean(line):
            current = None
            continue
        head, _, tail = line.partition(":")
        label = head.strip(" #*")
        bullet = BULLET.match(line)
        if not bullet and (REQUIRED.fullmatch(label) or OPTIONAL.fullmatch(label)):
            priority, current, blocked = (
                "nice" if OPTIONAL.fullmatch(label) else "must",
                None,
                False,
            )
            line = tail.lstrip("* ").strip()
            if not line:
                continue
        elif not bullet and (line.startswith("#") or OTHER.fullmatch(label)):
            priority, current, blocked = None, None, bool(OTHER.fullmatch(label))
            continue
        if priority:
            if (
                not bullet
                and current
                and (raw[:1].isspace() or line[0].islower())
                and not current[0].endswith((".", "!"))
            ):
                current[0] += " " + line
            else:
                current = [BULLET.sub("", line), priority]
                groups.append(current)
        elif not blocked and (
            bullet
            or re.search(
                r"\b(?:must|require\w*|experience|can|build|implement|test|design|debug|knowledge|proficien\w*)\b",
                line,
                re.IGNORECASE,
            )
        ):
            fallback.append((BULLET.sub("", line), "must"))
    return list(dict.fromkeys((short(s, 450), p) for s, p in groups or fallback if clean(s)))


def prepare(project, index, requirements, build, history, model):
    repo = project["repo"]
    matches = [c for c in index.chunks if c.repo == repo]
    facts = observations(matches)
    best = job_matches(repo, index, requirements, facts)
    claims, statements = [], []
    log = safe_read(build.get("run_output_path")) if build else ""
    for claim in project["claims"]:
        assessment, details = review(claim, repo, index, facts, log, model)
        claims.append(assessment)
        statements.extend(d for d in details if d not in statements)
    primary, statement, evidence = overview(project, matches, facts, best)
    if primary:
        statements.append({"text": statement, "evidence": evidence})
        if primary.path in history:
            statements.append(
                {
                    "text": f"Commit {history[primary.path][:9]} touched {primary.path}.",
                    "evidence": [
                        primary.ref,
                        {"type": "commit", "repo": repo, "commit": history[primary.path]},
                    ],
                }
            )
    status = build.get("status", "unknown") if build else "unknown"
    if build:
        text = f"The supplied build status is {status}."
        if build.get("run_exit_code") is not None:
            text += f" The recorded run exited with {build['run_exit_code']}."
        ref = {"type": "build", "repo": repo}
        for field in (
            ("build_log_path", "run_output_path")
            if status == "failure"
            else ("run_output_path", "build_log_path")
        ):
            lines = [short(s, 130) for s in safe_read(build.get(field)).splitlines() if clean(s)]
            candidate = next(
                (
                    s
                    for s in lines
                    if re.search(
                        r"\b(?:fatal error|traceback|assertionerror|failed|exception|missing|error:)\b",
                        s,
                        re.IGNORECASE,
                    )
                ),
                None,
            ) or next(iter(lines), None)
            if candidate:
                if status == "failure" and field == "build_log_path":
                    text += " The log records “" + candidate + "”."
                ref["quote"] = candidate
                break
        statements.append({"text": text, "evidence": [ref]})
    relevance = "No direct code match to the listed requirements was found."
    if best:
        _, req, c, _ = best[0]
        relevance = f"Inspect {c.path} for the requirement “{req}”."
        statements.append(
            {"text": relevance, "evidence": [c.ref, {"type": "job_description", "quote": req}]}
        )
    focus = "must" if any(p == "must" for _, p in requirements) else "nice"
    score = sum(s for s, _, _, p in best if p == focus) / max(
        1, sum(p == focus for _, p in requirements)
    )
    return (
        {
            "name": project["name"],
            "repo": repo,
            "overview": statement,
            "relevance": relevance,
            "build_status": status,
            "claims": claims,
            "statements": statements,
        },
        score,
        primary,
        best,
    )
