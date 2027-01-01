"""Conservative discourse spans with persistent source, time and attitude frames."""

import re
from .selective8 import atoms


def rx(p):
    return re.compile(r"\b(?:" + p + r")\b", re.I)


PAST = rx(
    r"previous(?:ly)?|old(?:er)?|historical|formerly|prior|earlier (?:implementation|build|release)|used to|once did|back then|last release|before the (?:update|change|patch)|original version"
)
NOW = rx(
    r"now|today|current(?:ly)?|actual(?:ly)?|present (?:code|version)|in fact|in reality|as implemented|latest|in practice|in this (?:build|implementation|version)|as shipped|my own (?:view|answer)|what really happens"
)
VOICE = rx(
    r"(?:my |the |a |our )?(?:teammate|colleague|reviewer|maintainer|coworker|manager|author|documentation|docs|manual|guide|specification|readme|tutorial|comment|someone|they|she|he|Alice|Bob)(?:[’\']s)?"
)
SAY = rx(
    r"sa(?:y|id|ys)|thought|assum\w+|guess\w*|argu\w+|claim\w*|suggest\w*|describ\w+|believ\w*|according to|wrote|told|insist\w*|report\w*|expect\w*|theory|opinion|position|interpretation|take|view|words|prediction|understanding|hypothesis|version of events"
)
REJECT = rx(
    r"(?:i|we) (?:take (?:that|it|this|the .+?) back|withdraw|retract|recant|disagree|reject|was wrong|stand corrected|meant the opposite)|scratch that|ignore (?:that|my|the) (?:earlier )?(?:claim|statement|answer)?|correction|(?:that|this|it|claim|idea|statement|guess|explanation|prediction|account|theory|description|assertion|assumption|interpretation) (?:is|was|seems|turned out to be) (?:simply |actually |entirely )?(?:false|wrong|incorrect|inaccurate|mistaken|misleading|untrue)|(?:that|it)[’\']s (?:wrong|incorrect)|that (?:is not|isn[’\']t) (?:true|right|correct|what)"
)
PROPOSAL = rx(
    r"(?:i|we) (?:would|could|propose|suggest|recommend|plan|prefer)|should (?:be|use|instead|change|add|return)|i[’\']d|let[’\']s|a proposal|proposed (?:change|version)"
)
HYP = rx(
    r"imagine|suppose|hypothetical\w*|what if|were we to|would|if .{0,65} were|if .{0,50} had been|could be"
)
MAY = rx(
    r"maybe|might|perhaps|possibly|probably|presumably|i think|not sure|unsure|i suspect|i guess|i assume|unclear|i wonder|could|seems? to"
)
COND = rx(r"if|unless|when|provided|only where|whenever|assuming")
NEG = rx(r"never|not|no|cannot|neither|without|fails to|\w+n[’\']t")
SUB = rx(
    r"it|this|that|they|the same|the former|the latter|the first|the second|these|its|that guess"
)
QUOTE = re.compile(r'“[^”]+”|‘[^’]+’|"[^"\n]+"|(?<!\w)\'[^\'\n]+\'')


def clauses(answer):
    # Protect quoted spans, then split only on boundaries outside those spans.
    spans = [m.span() for m in QUOTE.finditer(answer) if len(m[0].split()) >= 3]
    masked = list(answer)
    for a, b in spans:
        masked[a:b] = "Q" * (b - a)
    pos = 0
    for m in re.finditer(
        r"(?<=[.!?;])\s+|\n+|(?:,\s*|\s+)(?:but|however|whereas|and yet|instead,)(?:\s+|,\s*)|,\s+(?=(?:I|we) (?:would|could|suggest|propose))|(?<=:)\s+(?=Q{3})",
        "".join(masked),
        re.I,
    ):
        if m.start() > pos:
            yield answer[pos : m.start()].strip(), any(
                pos <= a < m.start() for a, b in spans
            )
        pos = m.end()
    if answer[pos:].strip():
        yield answer[pos:].strip(), any(pos <= a for a, b in spans)


def parse(answer):
    rows = []
    speaker = "candidate"
    version = "current"
    frame = "asserted"
    anchor = None
    for idx, (part, quote) in enumerate(clauses(answer)):
        if not part:
            continue
        actor = VOICE.search(part)
        explicit = NOW.search(part)
        reset = bool(
            explicit
            or re.match(
                r"(?:my conclusion|my answer|the code actually|the implementation itself|the implementation (?:does|is|returns|uses))\b",
                part,
                re.I,
            )
        )
        if reset:
            speaker = "candidate"
            version = "current"
            frame = "asserted"
            anchor = None
        if PAST.search(part) and not explicit:
            version = "historical"
            anchor = idx
        if actor and (
            SAY.search(part)
            or actor[0]
            .lower()
            .endswith(("manual", "documentation", "docs", "guide", "readme"))
            or part.endswith(":")
            or quote
        ):
            speaker = actor[0]
            frame = "reported"
            anchor = idx
        if not actor and rx(
            r"according to|it was said|i was told|the rumour|the rumor"
        ).search(part):
            speaker = "external"
            frame = "reported"
            anchor = idx
        retract = bool(REJECT.search(part))
        # Preserve a link to an earlier proposition even when neutral sentences intervene.
        links = []
        if anchor is not None and anchor != idx:
            links.append(anchor)
        if SUB.search(part) and rows:
            links.append(rows[-1]["clause"])
        if retract:
            candidates = [
                x for x in rows if x["status"] != "retraction" and x["operation"]
            ]
            if not candidates:
                candidates = rows[-1:]
            if candidates:
                ref = candidates[0 if rx("first|initial|earliest").search(part) else -1]
                links.append(ref["clause"])
                for x in rows:
                    if x["clause"] == ref["clause"]:
                        x.update(
                            retracted=True,
                            asserted=False,
                            status="retracted",
                            eligible=False,
                            retracted_by=idx,
                        )
        conditional = COND.search(part)
        hypothetical = bool(HYP.search(part))
        proposal = bool(PROPOSAL.search(part) and speaker == "candidate")
        uncertain = bool(MAY.search(part) or part.endswith("?"))
        if (hypothetical or proposal) and not conditional and not quote:
            frame = "proposed" if proposal else "hypothetical"
            anchor = idx
        if quote:
            status = "quotation"
        elif retract:
            status = "retraction"
        elif speaker != "candidate":
            status = "reported"
        elif version == "historical":
            status = "historical"
        elif proposal:
            status = "proposed"
        elif hypothetical:
            status = "hypothetical"
        elif uncertain:
            status = "uncertain"
        elif conditional:
            status = "conditional"
        else:
            status = frame
        for text in atoms(part) or [part]:
            pred = re.search(
                r"\b(replac\w*|turn\w*|convert\w*|transform\w*|maps?|swap\w*|substitut\w*|chang\w*|become\w*|encod\w*|decod\w*|return\w*|gives?|yields?|raises?|treat\w*|throw\w*|remov\w*|sort\w*|append\w*|writ\w*|keep\w*|set\w*|updates?|uses?|preserves?|ignore\w*)\b",
                text,
                re.I,
            )
            neg = bool(NEG.search(text))
            asserted = status in ("asserted", "conditional")
            rows.append(
                dict(
                    text=text,
                    clause=idx,
                    original=part,
                    speaker=speaker,
                    attribution="self" if speaker == "candidate" else "external",
                    subject=text[: pred.start()].strip() if pred else None,
                    operation=pred[0].lower() if pred else None,
                    object=text[pred.end() :].strip() if pred else None,
                    condition=part[conditional.start() :] if conditional else None,
                    polarity="negative" if neg else "positive",
                    negation=neg,
                    modality=status,
                    time=version,
                    version=version,
                    scope=anchor,
                    status=status,
                    asserted=asserted,
                    coreference=sorted(set(links)),
                    retracted=False,
                    quotation=quote,
                    reported=speaker != "candidate",
                    hypothetical=hypothetical
                    or proposal
                    or frame in ("proposed", "hypothetical"),
                    eligible=status == "asserted"
                    and not uncertain
                    and not quote
                    and not conditional
                    and speaker == "candidate"
                    and version == "current",
                    confidence=(
                        "uncertain"
                        if uncertain or conditional
                        else "rule-linked" if links else "local"
                    ),
                )
            )
        if retract or quote:
            speaker = "candidate"
            frame = "asserted"
            version = "current"
            anchor = None
    return rows


def filter_claims(checks, frames, allow):
    # A fact survives only with a unique matching assertion in the same scope.
    for i, x in enumerate(checks["claims"]):
        key = x["text"].strip(" .,;:").lower()
        found = [f for f in frames if f["text"].strip(" .,;:").lower() == key]
        x["attribution"] = [f["clause"] for f in found]
        if x["state"] == "UNKNOWN":
            continue
        valid = len(found) == 1 and found[0]["eligible"] and allow
        if valid and x.get("assertion") and "negated" in x["assertion"]:
            valid = found[0]["negation"] == x["assertion"]["negated"]
        if not valid:
            x.update(
                prior_state=x["state"],
                state="UNKNOWN",
                reason="unresolved attribution, polarity or scope",
            )
            for k in ("supported", "conflicts"):
                if i in checks[k]:
                    checks[k].remove(i)
    return checks
