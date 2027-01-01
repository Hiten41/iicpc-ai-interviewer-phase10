"""A targeted, constrained pass by the Phase 5 model. No generated reasoning."""

import json, math, re, time, urllib.request
from .resident import local
from .balanced import SYSTEM
from .ground8 import digest


def components(q):
    raw = re.split(
        r"\?\s+(?=[A-Z])|,\s*(?:and\s+)?(?=(?:how|what|when|why|which|does|do|where|whether)\b)|\s+and\s+(?=(?:how|what|when|why|which|does|do|where|whether)\b)",
        q,
        flags=re.I,
    )
    parts = []
    for v in raw:
        if len(v.strip(" ?,")) > 2:
            parts.append(v.strip(" ?,"))
    tags = {
        "conditions": r"\b(if|when|unless|condition|branch|choose|path|cases?)\b",
        "boundary": r"\b(threshold|cutoff|equal\w*|above|below|short\w*|at least|\d+)\b",
        "outcome": r"\b(return\w*|result|emit|output|happens?|produce\w*)\b",
        "exceptions": r"\b(exception\w*|fail\w*|invalid|errors?|missing|unknown|raise\w*)\b",
        "side_effects": r"\b(mutat\w*|modif\w*|changes?|update\w*|remove\w*|side effects?)\b",
        "order": r"\b(order|before|after|then|sequence)\b",
        "arguments": r"\b(pass\w*|argument\w*|paramet\w*|forward\w*)\b",
    }
    bits = [k for k, v in tags.items() if re.search(v, q, re.I)]
    if not parts:
        parts = [q]
    if len(parts) > 4:
        parts = parts[:3] + [" and ".join(parts[3:])]
    return dict(
        required=parts,
        dimensions=bits,
        optional="Names, syntax and internals not requested by the question.",
    )


def propose(label, votes):
    return label == "correct" or (
        len(votes) == 2
        and any(x[0] == "supported" for x in votes)
        and all(x[0] in ("partial", "supported") and x[1] >= 0.85 for x in votes)
    )


def prompt(material, q, answer, plan):
    data = json.dumps(
        dict(implementation=material["code"], question=q, answer=answer), ensure_ascii=True
    ).replace("<", r"\u003c")
    prefix = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n" + data + "\n"
    if material["extension"]:
        extra = "\n".join(x["quote"] for x in material["extension"])
        prefix += "Additional source " + json.dumps(extra[:1850]).replace("<", r"\u003c") + "\n"
    checks = " ".join(f"{i + 1}) {v}" for i, v in enumerate(plan["required"]))
    return prefix + (
        "Audit only the answer. For each requested part in order output Y if fully explained, M if missing or incomplete, F if explicitly false, U if uncertain. "
        "Allow equivalent wording. Check all named cases. Silence is M, never F. Ignore unasked details. "
        "As the LAST character give N if no extra assertion, X if an extra is unsupported, Z if a false addition. "
        f"Parts: {checks}. Return {len(plan['required']) + 1} letters only.<|im_end|>\n<|im_start|>assistant\n"
    )


def examine(server, material, q, answer, deadline):
    plan = components(q)
    p = prompt(material, q, answer, plan)
    n = len(plan["required"])
    report = dict(
        plan=plan,
        prompt_sha256=digest(p),
        seconds=0,
        state="not requested",
        grades=[],
        extra="unknown",
        confidence=[],
        proposed=None,
    )
    remaining = deadline - time.monotonic()
    if not server or remaining < 0.65 or len(p) > 6300:
        report["state"] = (
            "model unavailable"
            if not server
            else "insufficient time"
            if remaining < 0.65
            else "context limit"
        )
        return report
    request = dict(
        prompt=p,
        grammar="root ::= " + " ".join(["[YMFU]"] * n + ["[NXZ]"]),
        temperature=0,
        seed=37,
        n_predict=n + 2,
        cache_prompt=True,
        n_probs=8,
    )
    req = urllib.request.Request(
        server.base + "/completion",
        data=json.dumps(request).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    try:
        with local.open(req, timeout=min(remaining, 14.5)) as stream:
            result = json.load(stream)
        raw = result["content"].strip()
        report.update(raw=raw, usage=result.get("timings", {}))
        if result.get("truncated") or not re.fullmatch("[YMFU]{" + str(n) + "}[NXZ]", raw):
            report["state"] = "invalid or truncated response"
            return report
        conf = [
            math.exp(min(x["logprob"], 0))
            for x in result["completion_probabilities"]
            if x.get("token", "").strip()
        ]
        flags = [
            dict(
                component=i,
                judgment={"Y": "covered", "M": "missing", "F": "contradiction", "U": "unknown"}[c],
            )
            for i, c in enumerate(raw[:-1])
        ]
        extra = {"N": "none", "X": "unsupported", "Z": "false"}[raw[-1]]
        proposed = (
            "incorrect"
            if "F" in raw
            else "partially_correct"
            if "M" in raw or extra != "none"
            else "unknown"
            if "U" in raw
            else "correct"
        )
        report.update(
            grades=flags,
            extra=extra,
            state="measured",
            confidence=conf,
            proposed=proposed,
            minimum_confidence=min(conf) if len(conf) == n + 1 else None,
        )
    except (TimeoutError, OSError, KeyError, IndexError, TypeError, ValueError) as exc:
        report.update(state="inference failure", error=type(exc).__name__)
    finally:
        report["seconds"] = time.monotonic() - start
    return report
