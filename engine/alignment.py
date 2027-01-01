"""Align independent propositions to source-derived events, using a shared operation vocabulary."""

import re
from .slices import words, literal

# Operator meanings, independent of source project and question.
LEX = {
    "lower": "lower lowercase downcase casefold uncapitalize",
    "upper": "upper uppercase capitalize upcase",
    "strip": "strip trim whitespace",
    "lstrip": "lstrip",
    "rstrip": "rstrip",
    "split": "split tokenize divide separate partition",
    "join": "join combine concatenate assemble glue",
    "replace": "replace substitute map convert turn change translate become rewrite normalize",
    "collapse": "collapse compress coalesce reduce squeeze deduplicate merge single one",
    "pass": "pass forward propagate supply receive carry preserve relay use with",
    "call": "call invoke use route delegate choose dispatch run select enter take",
    "raise": "raise throw fail abort stop reject invalid exception error signal",
    "catch": "catch trap intercept handle",
    "append": "append push add collect accumulate include retain store emit keep",
    "extend": "extend concatenate merge",
    "pop": "pop remove undo discard delete drop rollback backtrack",
    "insert": "insert prepend place",
    "remove": "remove discard delete drop",
    "continue": "continue skip ignore omit bypass disregard nothing",
    "break": "break terminate stop halt exit",
    "store": "store write set update record assign save",
    "return": "return yield give produce output result become",
    "reverse": "reverse invert backward",
    "sort": "sort order rank arrange",
    "sorted": "sort order rank arrange",
    "filter": "filter exclude discard select",
    "sum": "sum total accumulate add",
    "encode": "encode serialize",
    "decode": "decode deserialize",
    "suffix": "suffix trailing ending end terminal final",
    "prefix": "prefix beginning leading start initial",
    "preserve": "preserve retain maintain keep end append add include",
    "optional": "optional option enable request ask if when unless provided supplied",
    "available": "present possible exist available nonempty previous preceding last prior earlier accumulated",
    "all": "all both every either each always regardless unconditional",
    "short": "short small below less under fewer lower",
    "long": "long large above greater over more higher",
    "boundary": "boundary threshold cutoff limit equality exact",
    "direct": "direct underlying uncached bypass regular ordinary",
    "unknown": "unsure uncertain guess maybe perhaps",
}
OPPOSITES = {
    "lower": "upper",
    "upper": "lower",
    "append": "pop",
    "pop": "append",
    "break": "continue",
    "continue": "break",
    "encode": "decode",
    "decode": "encode",
    "join": "split",
    "split": "join",
    "min": "max",
    "max": "min",
    "insert": "remove",
    "remove": "insert",
    "reverse": "preserve",
    "raise": "succeed",
    "preserve": "strip",
}
SYMBOLS = {
    ".": "dot period",
    "-": "dash hyphen minus",
    "_": "underscore",
    "/": "slash",
    " ": "space blank",
    ",": "comma",
    ":": "colon",
    ";": "semicolon",
    "|": "pipe",
    "+": "plus",
    "\\": "backslash",
    "\n": "newline",
}
STOP = set(
    "a an the is are it does with for that into by on use or if at to of as be only some this its and then will also in from".split()
)


def stems(token):
    out = {token}
    for end in ("s", "es", "ing", "ed", "ly", "er", "est"):
        if len(token) > len(end) + 2 and token.endswith(end):
            root = token[: -len(end)]
            out.update([root, root + "e"])
            if len(root) > 2 and root[-1] == root[-2]:
                out.add(root[:-1])
    return out


def vocab(text):
    return {s for token in words(text) for s in stems(token)}


def has(tokens, relation):
    return bool(tokens.intersection(LEX.get(relation, relation).split()))


def mentions(text, tokens, value):
    if value is None:
        return False
    s = str(value).lower()
    if s == "":
        return "empty" in tokens or "''" in text or '""' in text
    if s in SYMBOLS:
        return (
            bool(set(SYMBOLS[s].split()) & tokens)
            or "'" + s + "'" in text
            or '"' + s + '"' in text
            or (s != "." and s != " " and " " + s + " " in text)
        )
    if len(s) > 1 and len(set(s)) == 1 and s[0] in SYMBOLS:
        return (
            s in text
            or mentions(text, tokens, s[0])
            and bool(
                tokens
                & {"double", "two", "pair", "repeat", "run", "multiple", "adjacent", "consecutive"}
            )
        )
    return bool(words(s)) and all(bool(stems(t) & tokens) for t in words(s))


def split(answer):
    clean = " ".join(answer.replace(chr(96), "'").split())
    units = re.split(
        r"(?<=[.!?;])\s+|\s+(?:but|whereas|however|while|and then|and also)\s+|,\s+(?=(?:then|otherwise|it|and it|which)\b)",
        clean,
        flags=re.I,
    )
    # Keep coordinated arguments together. Split coordinated finite actions.
    pieces = []
    for u in units:
        left = ""
        for bit in re.split(r"\s+and\s+", u, flags=re.I):
            ww = words(bit)
            predicates = {
                x
                for k, v in LEX.items()
                if k
                not in (
                    "all",
                    "optional",
                    "available",
                    "short",
                    "long",
                    "boundary",
                    "unknown",
                    "suffix",
                    "prefix",
                )
                for x in v.split()
            }
            new = ww and (
                bool(stems(ww[0]) & predicates) or ww[0] in ("it", "then", "also", "both", "each")
            )
            if left and new:
                pieces.append(left)
                left = bit
            else:
                left = left + " and " + bit if left else bit
        if left:
            pieces.append(left)
    return pieces[:20]


def claim(raw, index):
    t = raw.lower()
    tok = vocab(t)
    neg = bool(
        re.search(r"\b(?:not|never|cannot|without|neither|no|isn't|doesn't|won't|can't)\b", t)
    )
    condition = re.search(r"\b(?:when|if|unless|for|at|under|above|below|on)\s+([^,;]+)", t)
    positions = [
        x
        for x in words(t)
        if x
        in (
            "before",
            "after",
            "then",
            "first",
            "last",
            "next",
            "prior",
            "later",
            "finally",
            "otherwise",
        )
    ]
    ops = [op for op in LEX if has(tok, op)]
    return dict(
        index=index,
        text=raw,
        subject=raw.split()[0] if raw.split() else "",
        operation=ops,
        object=raw.split(" ", 1)[-1],
        condition=condition[1] if condition else "",
        outcome=raw,
        ordering=positions,
        negation=neg,
        dependencies=[],
        side_effects=[
            o for o in ops if o in ("pop", "append", "insert", "remove", "reverse", "sort")
        ],
        supported=[],
        contradicted=[],
        evidence=[],
        status="unknown",
        tokens=tok,
    )


def literal_alignment(r, c):
    op = r["relation"]
    text = c["text"].lower()
    key = r["object"] if op in ("call", "pass", "catch", "raise") else op
    if not key or not re.search(r"(?<!\w)" + re.escape(str(key).lower()) + r"(?!\w)", text):
        return 0
    if op == "call" and not all(str(n) in text for n in r["points"]):
        return 0
    if op == "replace" and not all(x.lower() in text for x in r["arguments"]):
        return 0
    if op == "return" and str(r["object"]).lower() not in text:
        return 0
    if op == "pass" and "pass" not in c["operation"]:
        return 0
    if r.get("trigger") is not None and repr(r["trigger"]) not in text:
        return 0
    if r.get("suffix") and "suffix" not in c["operation"]:
        return 0
    return -1 if c["negation"] else 1


def align(r, c, all_reqs):
    text = c["text"].lower()
    tok = c["tokens"]
    op = r["relation"]
    obj = r["object"]
    neg = c["negation"]

    def match(k):
        return has(tok, k)

    def says(v):
        return mentions(text, tok, v)

    def sign(flag):
        return (-1 if neg else 1) if flag else 0

    if op == "call":
        calls = [v for v in all_reqs if v["relation"] == "call"]
        own = set(words(obj))
        contrast = own - {t for v in calls if v != r for t in words(v["object"])}
        named = re.search(r"(?<!\w)" + re.escape(obj.lower()) + r"(?!\w)", text)
        other = any(
            re.search(r"(?<!\w)" + re.escape(x["object"].lower()) + r"(?!\w)", text)
            for x in calls
            if x != r
        )
        unique = any(stems(w) & tok for w in contrast)
        points = sorted({k for v in calls for k in v["points"]})
        numbers = set(int(x) for x in re.findall(r"(?<!\w)-?\d{1,8}\b", text))
        targets = set(r["points"])
        stated = set(points) & numbers
        if len(points) > 1 and not stated:
            if match("short"):
                stated = {points[0]}
            elif match("long") or match("boundary"):
                stated = {points[-1]}
        if match("all") and tok & {
            "length",
            "input",
            "case",
            "size",
            "value",
            "argument",
            "path",
            "branch",
        }:
            stated = set(points)
        if targets:
            if not targets.intersection(stated):
                return 0
            if other and not named:
                return -1
            if named or unique:
                return sign(True)
            # Distinctive modifiers can mark the unqualified alternative.
            if not contrast and match("direct") and not other:
                return sign(True)
            if any((set(words(v["object"])) - own) & tok for v in calls if v != r) and not named:
                return -1
            return 0
        if named or unique:
            cond = words(" ".join(g["predicate"] for g in r["condition"]))
            if not cond or not tok.intersection(cond):
                return 0
            if len(r["condition"]) == 1 and r["condition"][0]["when"] == neg:
                return -1
            return 1
        return 0
    if op == "pass":
        ident = set(words(obj))
        if not (says(obj) or ident & tok and len(ident & tok) >= max(1, len(ident) - 1)):
            return 0
        if tok & {"ignore", "drop", "discard", "omit", "change", "lose"}:
            return -1
        if r["all_paths"] and "only" in tok and len(r["destinations"]) > 1:
            return -1
        if not match("pass"):
            return 0
        if r["all_paths"] and len(r["destinations"]) > 1 and not match("all"):
            return 0
        return sign(True)
    if op in ("raise", "catch"):
        typed = says(obj) or obj.lower() in text
        errors = re.findall(r"\b\w+(?:error|exception)\b", text)
        if errors and not typed and match(op):
            return -1
        if not typed and not match(op):
            return 0
        if op == "raise" and r["conditional"]:
            if (tok & {"always", "unconditional", "regardless", "every"}) and not match("optional"):
                return -1
            if not match("optional") or not (
                tok & {"reject", "invalid", "bad", "fail", "error", "exception"} or typed
            ):
                return 0
        return sign(True)
    if op == "replace":
        if len(r["arguments"]) < 2:
            return 0
        x, y = map(literal, r["arguments"][:2])
        if x is None or y is None:
            return 0
        if not says(y) or not (match("replace") or match("collapse")):
            return 0
        if not says(x):
            return 0
        if r.get("repeat") and not match("collapse"):
            return 0
        return sign(True)
    if op == "store":
        return sign(match(op) and says(obj) and says(r["value"]))
    if op == "return":
        if r["condition"]:
            # Require the predicate as well as its outcome. Separate sibling exits.
            if not c["condition"]:
                return 0
            for guard in r["condition"]:
                p = guard["predicate"]
                relevant = vocab(p) - STOP
                if not relevant or not relevant <= vocab(c["condition"]):
                    return 0
                inverted = (
                    bool(vocab(c["condition"]) & {"no", "not", "false", "missing", "empty"})
                    or "unless" in tok
                )
                if inverted == guard["when"]:
                    return 0
            neg = False
        if not match(op):
            return 0
        val = literal(obj)
        if val is not None and says(val):
            return sign(True)
        if (
            val is not None
            and type(val) in (int, bool)
            and re.search(r"\b(?:true|false|\d+)\b", text)
        ):
            return -1
        return sign(bool(obj and says(obj) and len(obj) > 1))
    if r.get("separator") is not None:
        if not match("suffix") or not says(r["separator"]):
            return 0
        if match("strip") or match("pop"):
            return -1
        return sign(match("preserve") or match("append"))
    trigger = r.get("trigger")
    if trigger is not None:
        if not says(trigger):
            return 0
        if any(
            v.get("trigger") != trigger
            and isinstance(v.get("trigger"), str)
            and str(trigger) in v["trigger"]
            and says(v["trigger"])
            for v in all_reqs
        ):
            return 0
    if op in OPPOSITES and match(OPPOSITES[op]) and not match(op):
        if (
            trigger is not None
            or op in ("lower", "upper", "encode", "decode")
            and not tok & {"letter", "capital", "case"}
        ):
            return -1
    if not match(op):
        return 0
    if r.get("nonempty") and not match("available"):
        return 0
    if r.get("nonempty") and tok & {"always", "regardless", "unconditional"}:
        return -1
    if op in ("append", "insert", "remove", "pop") and not (
        trigger is not None or r.get("suffix") or r.get("prefix")
    ):
        if r.get("arguments") and not any(
            says(literal(x) if literal(x) is not None else x) for x in r["arguments"]
        ):
            return 0
    if op in ("strip", "split", "join", "encode", "decode") and r.get("arguments"):
        if not all(says(literal(x)) for x in r["arguments"] if literal(x) is not None):
            return 0
    return sign(True)


def grade(spec, answer, arm="D", model=None):
    reqs = spec["requirements"]
    pieces = split(answer) if arm != "C" else [answer]
    claims = [claim(a, i) for i, a in enumerate(pieces)]
    verified = set()
    conflicts = []
    extras = []
    nli = []

    def mark(c, r, v):
        if v > 0:
            verified.add(r["id"])
            c["supported"].append(r["id"])
        elif v < 0:
            conflicts.append(r["id"])
            c["contradicted"].append(r["id"])
        if v:
            c["dependencies"].append(r["event"])
            c["evidence"].append(r["source"])

    for c in claims:
        for r in reqs:
            v = literal_alignment(r, c) if arm == "C" else align(r, c, reqs)
            mark(c, r, v)
        if re.search(r"\b(?:also|additionally|furthermore|besides|in addition)\b", c["text"], re.I):
            extras.append(c["index"])
        if has(c["tokens"], "unknown"):
            extras.append(c["index"])
        if c["tokens"] & {
            "persist",
            "log",
            "network",
            "database",
            "upload",
            "filesystem",
            "write",
            "disk",
            "delete",
        } and not any(
            r["id"] in c["supported"]
            and (
                r["relation"] == "store"
                or c["tokens"] & {"delete"}
                and r["relation"] in ("remove", "pop")
            )
            for r in reqs
        ):
            extras.append(c["index"])
    if arm != "C":
        for c in claims:
            if "after" in c["ordering"] or "before" in c["ordering"]:
                # Compare explicitly ordered operations, with the second clause as the landmark.
                parts = re.split(r"\b(before|after)\b", c["text"].lower(), maxsplit=1)
                if len(parts) != 3:
                    continue
                left, order, right = parts
                for a in reqs:
                    for b in reqs:
                        if a["event"] >= b["event"] or a["relation"] == b["relation"]:
                            continue
                        earlier, later = (left, right) if order == "before" else (right, left)
                        if has(vocab(earlier), b["relation"]) and has(vocab(later), a["relation"]):
                            mark(c, a, -1)
        # Explicit sequencing can contradict order even across sentence boundaries.
        for c in claims:
            if not set(c["ordering"]) & {"then", "next", "finally", "later"}:
                continue
            for prev in claims[: c["index"]]:
                for i in c["supported"]:
                    if any(
                        reqs[j]["event"] > reqs[i]["event"]
                        and reqs[j]["condition"] == reqs[i]["condition"]
                        for j in prev["supported"]
                    ):
                        mark(c, reqs[i], -1)
        # Reject a universal assertion for a conditional validation or exceptional exit.
        for r in reqs:
            if r.get("conditional"):
                for c in claims:
                    if c["tokens"] & {"always", "unconditional", "regardless"} and c[
                        "tokens"
                    ] & vocab(" ".join(g["predicate"] for g in r["condition"])):
                        mark(c, r, -1)
    if arm == "E" and model is not None and spec["status"] == "resolved" and not conflicts:
        # Bidirectional NLI can bridge wording only. Never create evidence for an unproven path.
        pairs = [
            (c, r)
            for c in claims
            for r in reqs
            if r["id"] not in verified
            and not c["negation"]
            and not r.get("points")
            and not r.get("trigger")
            and not r.get("conditional")
            and not r["condition"]
            and r["relation"] not in ("pass", "call", "return", "replace", "store")
        ][:12]
        if pairs:
            scores = model.infer(
                [
                    p
                    for c, r in pairs
                    for p in [(r["description"], c["text"]), (c["text"], r["description"])]
                ]
            )
            for j, (c, r) in enumerate(pairs):
                both = scores[j * 2 : j * 2 + 2]
                nli.append(dict(claim=c["index"], requirement=r["id"], scores=both))
                if min(v["entailment"] for v in both) >= 0.88:
                    mark(c, r, 1)
    for c in claims:
        c["status"] = (
            "contradicted" if c["contradicted"] else "supported" if c["supported"] else "unknown"
        )
        if not c["supported"] and len(c["tokens"] - STOP) > 1:
            extras.append(c["index"])
        del c["tokens"]
    missing = [r["id"] for r in reqs if r["id"] not in verified]
    if spec["status"] != "resolved":
        label = "insufficient"
    elif conflicts:
        label = "contradicted"
    elif not verified:
        label = "insufficient"
    elif missing or extras or len(pieces) >= 20:
        label = "partial"
    else:
        label = "supported"
    return dict(
        label=label,
        claims=claims,
        missing=missing,
        conflicts=sorted(set(conflicts)),
        unverified=sorted(set(extras)),
        nli=nli,
        reason=", ".join(spec["uncertainty"])
        or {
            "supported": "all selected source relationships matched",
            "partial": "incomplete or extra unverified proposition",
            "insufficient": "no verified claim alignment",
            "contradicted": "contrary source relationship",
        }[label],
    )
