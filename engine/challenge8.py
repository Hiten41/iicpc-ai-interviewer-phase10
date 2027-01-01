"""A one-token alternative to the multi-character audit for focused risks.
Triggered by source structure and the question, independently of reviewer labels."""

import ast, json, math, re, time, urllib.request
from .ground8 import digest
from .resident import local
from .semantic8 import components


def challenge(material, q, answer, verification):
    # Within a single model decision only one audit is used.
    if material["links"] and len(material["extension"]) >= 2:
        # Compact typed source transferred from the additional checked ranges.
        link = material["links"][0]
        facts = [
            f"On {link['argument']}={link['key']!r} the mapping dispatches to {link['callee']}."
        ]
        for ref in material["extension"]:
            if not ref["quote"].startswith("def "):
                continue
            fn = ast.parse(ref["quote"]).body[0]
            if ast.get_docstring(fn):
                fn.body = fn.body[1:]
            for n in ast.walk(fn):
                if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call):
                    n.exc.args = []
            facts.append(ast.unparse(fn))
        if sum(len(v) for v in facts) > 1400:
            return None
        return dict(
            kind="path",
            facts=facts,
            instruction="Check each requested step and failure at its own call site. Distinguish the caller from helpers. Is every requested outcome explained correctly with no invented extra?",
            options={
                "A": "complete and accurate",
                "B": "omitted step or outcome",
                "C": "false or unsupported assertion",
                "D": "uncertain",
            },
        )
    if len(verification["typed"]) >= 2:
        roles = []
        for t in verification["typed"]:
            names = {"str": "strings?|text|str", "bytes": "bytes?"}[t]
            if re.search(r"\b(?:" + names + r")\b", q, re.I):
                roles.append(t)
        if len(roles) >= 2:
            facts = [
                x["guard"] + " -> " + x["source"].strip()
                for x in verification["facts"]
                if x["kind"] == "conversion"
            ]
            return dict(
                kind="typed",
                facts=facts,
                instruction="Does the answer explain the operation for EACH of these distinct input cases? Count an omitted case as missing even if the other case is right. Check the question too.",
                options={
                    "A": "only some cases covered",
                    "B": "all requested cases covered correctly",
                    "C": "reversed or false behavior",
                    "D": "unclear",
                },
            )
    return None


def targeted(server, material, q, answer, risk, deadline):
    data = json.dumps(
        dict(implementation=material["code"], question=q, answer=answer), ensure_ascii=True
    ).replace("<", r"\u003c")
    from .balanced import SYSTEM

    prefix = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n" + data + "\n"
    p = (
        prefix
        + "Evidence: "
        + ("\n".join(risk["facts"])).replace("<|", "\\u003c|")
        + "\n"
        + risk["instruction"]
        + "\n"
        + "\n".join(k + ". " + v for k, v in risk["options"].items())
        + "\nLetter only.<|im_end|>\n<|im_start|>assistant\n"
    )
    r = dict(
        plan=components(q),
        targeted=risk,
        prompt_sha256=digest(p),
        seconds=0,
        proposed=None,
        state="not requested",
    )
    if not server or deadline - time.monotonic() < 0.65 or len(p) > 6200:
        r["state"] = "model unavailable" if not server else "insufficient time or context"
        return r
    t = time.monotonic()
    req = urllib.request.Request(
        server.base + "/completion",
        data=json.dumps(
            dict(
                prompt=p,
                grammar="root ::= [ABCD]",
                temperature=0,
                cache_prompt=True,
                seed=37,
                n_predict=1,
                n_probs=8,
            )
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with local.open(req, timeout=max(0.01, min(15, deadline - time.monotonic()))) as stream:
            b = json.load(stream)
        if b.get("truncated"):
            raise ValueError("truncated")
        code = b["content"].strip()
        grade = (
            ("correct", "partially_correct", "incorrect", "unknown")
            if risk["kind"] == "path"
            else ("partially_correct", "correct", "incorrect", "unknown")
        )
        confidence = math.exp(min(0, b["completion_probabilities"][0]["logprob"]))
        r.update(
            raw=code,
            proposed=grade["ABCD".index(code)],
            minimum_confidence=confidence,
            usage=b.get("timings"),
            state="measured",
            assessment=risk["options"][code],
        )
    except (KeyError, OSError, ValueError, TypeError, IndexError) as exc:
        r.update(state="inference failure", error=type(exc).__name__)
    finally:
        r["seconds"] = time.monotonic() - t
    return r
