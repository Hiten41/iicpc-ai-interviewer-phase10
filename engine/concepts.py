"""Align claim relations with a specification created without access to the answer."""

import re
from .specifications import spec
from .relations import relation

# Each rule relates an action to its object/outcome, after its AST shape is verified.
FRAMES = {
    "identity": dict(
        identity=r"(?:returns?|passes through) (?:the )?(?:same|original|input|existing) (?:datetime|value|object|instance)|(?:comes?|goes?) (?:straight )?back|(?:returns?|leaves?) (?:it|the object) (?:as.is|alone|unchanged)|return dt\b",
        zone=r"(?:keeps?|retain\w*|preserv\w*|with) (?:its |the )?(?:own |original |existing )?(?:time ?zone|zone|tzinfo)|(?:zone|tzinfo) (?:unchanged|intact|alone)|(?:original|same|input) \w+ (?:unchanged|untouched|as.is)",
        observation=r"(?:tests?|checks?) (?:whether |if )?tzinfo",
        conflict=r"a copy|new (?:datetime|object)|converts?|replaces?|overwrites?|drops?|to utc|default zone instead|different (?:zone|object)",
    ),
    "magnitude": dict(
        magnitude=r"absolute (?:value|tolerance|delta|magnitude)|sign [^.]{0,22}(?:immaterial|irrelevant|ignored)|(?:made|becomes?|to) positive|abs\(",
        boundary=r"includ\w* (?:both |the )?(?:endpoints|bound|equal)|(?:equal|exact|boundary|endpoint)[^.]{0,45}(?:true|counts|accept|included|pass|succeeds)|inclusive|<=",
        conflict=r"reject|invalid|strict(?:ly)?|exclud|fails?|always false|not included",
    ),
    "fallback": dict(
        config=r"config\w*[^.]{0,26}(?:first|wins|takes precedence|has priority)|first [^.]{0,20}config",
        env=r"(?:stripp\w+|trim\w+|nonblank|non-?empty) (?:the )?env\w*|env\w*[^.]{0,32}(?:empty|blank|stripped|trimmed)",
        default=r"(?:then|finally|over|otherwise|last)[^.]{0,46}(?:expand\w*|home)[^.]{0,23}(?:fallback|default|path)|(?:default|fallback)[^.]{0,30}(?:expanded|home)",
        observation=r"(?:checks?|reads?) (?:the )?config\w*",
        conflict=r"(?:environment|env|default)[^.]{0,22}(?:first|wins|overrides|ahead of)|config\w* last|ignores? (?:a\w* )?config",
    ),
    "imports": dict(
        native=r"(?:prefer\w*|first|tries) [^.]{0,28}(?:windll|dll)|(?:native dll|windll)[^.]{0,22}(?:wins|first|priorit|preferred)",
        registry=r"(?:then|otherwise|failing that|next|second|fallback)[^.]{0,32}(?:registry|winreg)",
        fallback=r"(?:otherwise|fallback|falls back|if [^.]{0,22}(?:missing|fails)|on (?:import|failure))[^.]{0,32}(?:environment|env)|(?:environment|env)[^.]{0,33}(?:missing|fail|importerror|unavailable|absent)",
        observation=r"imports? ctypes",
        conflict=r"(?:environment|registry)[^.]{0,20}(?:first|precedence|always wins)|(?:even if|without) windll|requires winreg|always (?:uses|selects) ctypes",
    ),
    "nul": dict(
        preserve=r"(?:append|keep|preserv|retain|emit|cop)\w* (?:an? |the )?(?:null|nul|zero)|(?:nul|null|zero)[^.]{0,18}(?:survives|unchanged|kept|preserved)",
        skip=r"(?:skip|bypass|avoid|without|no )\w*[^.]{0,20}(?:replacement|table|lookup)",
        observation=r"checks? (?:for )?(?:a )?zero",
        conflict=r"(?:discard|remove|drop|delete)\w* (?:the )?(?:zero|nul)|negative index|looks? up (?:the )?(?:last|final)",
    ),
    "out_of_range": dict(
        skip=r"(?:skips?|omits?|drops?|ignores?) (?:just |only )?(?:the |that |this )?(?:character|code point)|(?:character|point)[^.]{0,23}(?:nothing|omitted|ignored|skipped)|no output",
        resume=r"(?:conversion|processing|loop|iteration) continu\w*|(?:later|subsequent|remaining|next) (?:input|characters?|code point)[^.]{0,24}(?:handled|processed|converted)|moves? on",
        observation=r"(?:catches|handles) indexerror|indexerror (?:is )?caught",
        conflict=r"(?:stop|abort|propagat|raises?|terminat)\w*|copied|preserved|unchanged|replaced with",
    ),
    "join": dict(
        offset=r"minus (?:one|1)|subtracts? (?:one|1)|-\s*1|zero.based[^.]{0,34}(?:one|1)",
        join=r"(?:join|concatenat)\w*[^.]{0,58}in (?:input )?(?:order|sequence)[^.]{0,30}(?:no separator|without|directly)|(?:concatenat|join)\w* directly in (?:order|sequence)",
        observation=r"collects? (?:the )?replacement",
        conflict=r"directly (?:the )?(?:array )?index|reverse|with spaces|plus one",
    ),
    "adapter": dict(
        identity=r"(?:built.in|default|float)[^.]{0,34}(?:unchanged|directly|fast path|as.is|unwrapped)",
        forbidden=r"(?:custom|user.supplied|guard|wrapped)[^.]{0,70}(?:dict\w* (?:or|and) list\w*|lists? (?:and|or) dict\w*)",
        failure=r"(?:rais\w*|with|throw\w*|produces?) (?:a )?value ?error",
        observation=r"special case for float",
        conflict=r"accepts? (?:all|every|dict|list)|to strings|type ?error|always wrapped|allows? (?:dict|list)",
    ),
    "numeric": dict(
        transfer=r"(?:match|token)[^.]{0,26}(?:helper|convert|pass)|(?:pass|forward)\w*[^.]{0,30}match",
        fraction=r"(?:float part|fraction\w*|floats?)[^.]{0,52}(?:callback|parse_float|hook|converter)",
        integer=r"(?:int\w*|integer forms)[^.]{0,28}(?:base (?:zero|0|detect)|automatic base|,\s*0)",
        observation=r"finds? (?:a )?number[^.]*regular expression",
        conflict=r"(?:every|all) [^.]{0,45}parse_float|base (?:ten|10)|bypass|including integers|always (?:uses?|calls?)",
    ),
}


def assess(scopes, question, answer):
    if not scopes or len(answer) > 1200 or len(question) > 600:
        return
    try:
        s = spec(scopes, question)
    except (
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
        SyntaxError,
        RecursionError,
        OverflowError,
    ):
        return
    if not s:
        return
    a = " ".join(answer.lower().replace(chr(96), "").replace("’", "'").split())
    claims = []
    required = {v["concept"]: v["expected"] for v in s["required"]}

    def put(key, text, status, condition="", outcome=""):
        claims.append(
            dict(
                text=text,
                subject=s["subject"],
                operation=key,
                condition=condition or s["conditions"] or question,
                outcome=outcome or required.get(key, key),
                negation=bool(
                    re.search(
                        r"\b(?:not|never|neither|without|cannot|doesn't|isn't|drops?|missing|falsy|absent)\b|!=",
                        text.lower(),
                    )
                ),
                evidence=s["evidence"],
                support=status,
                material=True,
            )
        )

    def has(expr):
        return re.search(expr, a)

    def align(key, expr, yes=True):
        m = has(expr)
        if m:
            put(key, m[0], "supported" if yes else "contradicted", outcome="" if yes else m[0])
        return bool(m)

    def reject(expr):
        return align("conflict", expr, False)

    kind = s["kind"]
    facts = s["facts"]
    for key, expr in FRAMES.get(kind, {}).items():
        align(key, expr, key != "conflict")
    if kind == "identity":
        # Under an identity guard a returned, unmodified object retains its fields.
        align("identity", r"\b(?:the )?(?:same|identical|original) (?:instance|object|datetime)\b")
        align(
            "zone",
            r"\b(?:original|same|unchanged|existing) (?:zone|tzinfo|timezone)\b|(?:zone|timezone|tzinfo) (?:stays|remains|is) (?:intact|unchanged|unmodified)\b",
        )
        reject(r"\b(?:new|different|changed|another) (?:instance|object|zone|tzinfo|timezone)\b")
    if kind == "out_of_range":
        align("resume", r"\b(?:and|then) (?:it )?(?:continues?|resumes?|proceeds?)\b")
    if kind == "concrete":
        from .concrete import output_claim

        claim = output_claim(answer, facts["value"])
        if claim:
            text, ok, value = claim
            put("result", text, "supported" if ok else "contradicted", facts["params"], value)
            extra = answer.strip()[len(text) :].strip(" .")
            if extra:
                put("unverified clause", extra, "unknown")
    elif kind == "relation":
        for key, text, ok, cond, out in relation(s, a):
            put(
                key,
                a.split(". ")[0] if key == "condition" else text,
                "supported" if ok else "contradicted",
                cond,
                out,
            )
    elif kind == "temporal":
        z = r"(?:time ?zone|zone|tzinfo|tz\b)"
        d = r"(?:calendar (?:date|day)|day|date|today)"
        align(
            "day",
            rf"(?:{d}[^.]*?(?:in|using|from|with|by) [^.,]{{0,32}}{z}|{z}[^.]{{0,46}}?(?:determin|affect|choose|find|select|decid|comput|pick|obtain|get|which)\w*[^.]{{0,28}}?{d}|zoned (?:day|date)|now\([^)]*(?:zone|tz)\w*\))",
        )
        keep = rf"(?:(?:keep|retain|preserv|attach|carr|reus|pass|include|propagat|appl)\w*[^.]{{0,25}}?{z}|{z} (?:is )?(?:attached|retained|kept|preserved|carried|applied)|(?:midnight|start.of.day|time\()[^.]*?(?:same |given |supplied |that |tzinfo=){z}|(?:zoned|aware) midnight)"
        drop = rf"(?:(?:drop|discard|strip|lose|omit|remove|clear|ignore)\w*[^.]{{0,25}}?{z}|(?:naive|zoneless|unzoned) (?:midnight|result|time)|(?:midnight|result|time) (?:is )?(?:naive|without (?:a )?{z})|{z} (?:is )?(?:lost|dropped|discarded)|tzinfo\s*=\s*none)"
        align("construction", keep, facts["keep"])
        align("construction", drop, not facts["keep"])
        reject(
            r"(?:utc|local|system) (?:date|day)|(?:date|day) (?:always )?(?:from|in) (?:utc|local time)|(?:noon|12 pm|yesterday|tomorrow)|(?:does not|never|cannot) (?:use|keep|retain|propagate|preserve|choose|pick|return)"
        )
        align("observation", r"(?:gets?|chooses?|finds?) (?:the )?current date")
    elif kind == "text_error":
        error = facts["error"].lower()
        a = re.sub(r"\b(type|value|attribute) error\b", r"\1error", a)
        attempt = align(
            "attempt",
            r"(?:\bdecod(?:e|ing)\b|already decoded (?:text|input)|\bstr(?:ing)?\b[^.]{0,25}attributeerror)",
        )
        caught = align(
            "failure",
            r"(?:no |missing |lacks? (?:a )?|cannot |fails? to )decode|decod\w*[^.]{0,24}(?:fails?|absent|missing|unavailable)|(?:catch\w*|handl\w*|trap\w*|intercept\w*) (?:the |an? )?attributeerror|attributeerror (?:is )?(?:caught|handled|translated)",
        )
        terminal = align(
            "exception",
            r"(?:rais\w*|throw\w*|becomes?|ends in|trips?|results? in|produces?|translat\w* to|turn\w* into|signals?) (?:an? |the )?"
            + error
            + r"\b",
        )
        if terminal:
            put("exit", error, "supported", outcome="exception terminates execution")
            if attempt and not caught:
                put(
                    "failure",
                    "decode to " + error,
                    "supported",
                    outcome="failed decode implied by specified translation",
                )
        reject(
            r"accepts? (?:the )?(?:str|text)|(?:passes?|sends?|forwards?) [^.]{0,30}to loads|encodes? (?:the )?text|(?:successfully |then )?(?:calls?|runs?|reaches?) loads|returns? normally|(?:never|not|doesn't) (?:raise|decode|catch|fail|throw)|(?:propagates?|leaks?|raises?) (?:an? )?attributeerror|decode (?:works|succeeds)"
        )
        for found in re.finditer(r"\b(?:type|value|runtime|key|index|unicode|os)error\b", a):
            if found[0] != error:
                put("exception", found[0], "contradicted", outcome=found[0])
    elif kind == "environment":
        left, right = [re.escape(k.lower()) for k in facts["flags"]]
        target = re.escape(facts["selected"].lower())
        pair = rf"(?:{left} (?:and|or|nor) {right}|{right} (?:and|or|nor) {left}|(?:shell )?(?:indicators?|variables?|flags?))"
        flag = rf"(?:\b{left}\b|\b{right}\b)"
        fallback = rf"(?:ordinary|default|fallback|original|standard|{re.escape(facts['fallback'].lower())})"
        absent = rf"(?:(?:neither|no) {pair}|(?:both )?{pair} (?:must (?:both )?be|are (?:both )?|are|remain|must be|have to be) ?(?:empty|absent|unset|false|falsy|blank|missing)|(?:empty|unset|falsy|absent|blank) {pair}|not \({pair}\))"
        if not align("guards", absent):
            align(
                "guards",
                rf"(?:(?:truthy|nonempty|non-empty|nonblank|either) {pair}[^.]{{0,36}}(?:{fallback}|blocks?|prevents?|rules out)|{pair}[^.]{{0,26}}(?:truthy|nonempty|set)[^.]{{0,34}}(?:{fallback}|blocks?|prevents?)|{fallback}[^.]{{0,36}}if (?:either )?{pair}[^.]{{0,20}}(?:set|truthy|nonempty))",
            )
        probe = align(
            "probe",
            r"(?:non-?none|valid|detected|existing|available|found) (?:\w+ )?(?:folder|directory)|(?:folder|directory|_folder\(\))[^.]{0,27}(?:succeed|found|exist|available|detectable|not none|non-?none|resolves|located|present)|(?:find|detect|locate)\w* (?:an? |the )?(?:\w+ )?(?:folder|directory)",
        )
        if probe and has(
            rf"\b(?:{target}|switch\w*|choose\w*|select\w*|require\w*|only|must|needs?|otherwise)\b"
        ):
            put(
                "selection",
                has(
                    rf"\b(?:{target}|switch\w*|choose\w*|select\w*|require\w*|only|must|needs?|otherwise)\b"
                )[0],
                "supported",
            )
        align("observation", r"checks? (?:for )?(?:an? )?\w* ?folder")
        reject(
            rf"(?:requires?|needs?|must have|depends on) (?:an? )?(?:non-?empty|truthy|set|nonblank) {flag}|{flag} (?:must|needs? to) be (?:set|non-?empty|truthy)|(?:non-?empty|truthy|nonblank) {flag}[^.]{{0,23}}(?:chooses?|selects?|enables?|triggers?|returns?) {target}|(?:chooses?|selects?|switches to|returns?) {target} (?:if|when|with) (?:either )?(?:a )?(?:non-?empty |truthy ){flag}|(?:alone|always) (?:always )?(?:selects?|returns?|chooses?) {target}|(?:folder|directory)[^.]{{0,16}}(?:is none|fails|not needed|unnecessary)|(?:without|regardless of) (?:an? |the )?(?:\w+ )?folder|(?:both|only if both) {flag} and {flag} (?:are|must be) (?:truthy|nonempty)|(?:either|one of) {pair} (?:is|must be) (?:empty|absent|falsy)"
        )
        # A conjunction of blockers does not establish that either one suffices.
        if has(
            rf"(?:truthy|non-?empty|set) {flag} and {flag}|{flag} and {flag} (?:are )?(?:truthy|non-?empty|set)"
        ):
            put("unresolved quantifier", a, "unknown")
        reject(
            rf"(?:choose|select|return)\w* {fallback} (?:when|if) (?:both|neither)|(?:neither|both) {pair}[^.]+(?:selects?|returns?|chooses?) (?:the )?{fallback}|(?:selects?|chooses?|returns?) {target} (?:even )?(?:when|if) {flag} (?:is )?(?:non-?empty|truthy|set)"
        )
    # Additional assertions can veto support. They never establish it.
    if kind == "relation":
        # Multiple distinct reachable outputs refute a universal return.
        reject(r"\b(?:always returns? \w+|never returns?|does not return)\b")
    elif kind == "text_error":
        reject(r"\b(?:returns? normally|never raises?)\b")
    elif has(r"\b(?:always|never|does not return)\b"):
        put("unresolved quantifier", a, "unknown")
    if has(r"\b(?:terminates the process|deletes? (?:the )?input|changes? the original)\b"):
        put("additional effect", a, "unknown")
    for extra in re.finditer(
        r"(?:\b(?:also|additionally|furthermore|as well as|in addition)\b|(?:and|then|it) (?:logs?|writes?|records?|caches?|persists?|stores?|uploads?|sends?|modifies?|mutates?|prints?|saves?|deletes?|increments?|updates?|creates?|opens?|closes?)\b)[^.]*",
        a,
    ):
        put("additional", extra[0], "unknown")
    for sentence in re.split(r"(?<=[.!?])\s+|;\s*", a):
        if not sentence or re.fullmatch(
            r"(?:basically|in brief|in short|as far as i can tell)[,.]?", sentence
        ):
            continue
        if not any(
            c["text"].lower().strip(" .") in sentence or sentence.strip(" .") in c["text"].lower()
            for c in claims
        ):
            put("unresolved", sentence, "unknown")
    if (
        has(r"\b(?:not|never|doesn't|cannot|can't|no longer|isn't|except when|unless)\b")
        and kind != "relation"
    ):
        if not re.search(r"\bnot none\b", a) or len(re.findall(r"\bnot\b", a)) > 1:
            put("unresolved negation", a, "unknown")
    if kind not in ("relation", "concrete"):
        for clause in re.split(r"\b(?:but|however|although|yet|and it|and the function)\s+", a)[1:]:
            if not any(c["text"] in clause or clause.strip(" .") in c["text"] for c in claims):
                put("unresolved clause", clause, "unknown")
    supported = {c["operation"] for c in claims if c["support"] == "supported"}
    missing = sorted(set(required) - supported)
    if any(c["support"] == "contradicted" for c in claims):
        label = "contradicted"
    elif not supported:
        label = "insufficient"
    elif missing or any(c["support"] == "unknown" for c in claims):
        label = "partial"
    else:
        label = "supported"
    return dict(specification=s, claims=claims, missing=missing, label=label)
