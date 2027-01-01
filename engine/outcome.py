"""Require an explicit result or a relationship before granting free-form full credit."""
import re

from .balanced import Grader as Balanced

# Effects must be visible in inspected functions even when both rubric orders accept them.
EFFECTS = [
    (r"\b(?:log(?:s|ged|ging)?|audit(?:s|ed|ing)?|warnings?)\b", r"\b(?:log\w*|warn\w*|print|audit\w*)\b"),
    (r"\b(?:disk|filesystem|writ(?:e|es|ing) to (?:a |the )?file|persistent|persist(?:s|ed)?)\b", r"\b(?:open|write\w*|save\w*|store\w*|persist\w*|commit)\b"),
    (r"\b(?:network|download\w*|upload\w*|remote server)\b", r"\b(?:socket|http\w*|url\w*|request\w*|send\w*|download\w*|upload\w*)\b"),
]
EXPLICIT_RESULT = re.compile(
    r"\b(?:return(?:s|ed|ing)?|result(?:s|ing)?|output|yield(?:s|ed|ing)?|produce(?:s|d)?|"
    r"raise(?:s|d)?|raising|throws?|reject(?:s|ed)?|error|exception|fallback|default|"
    r"unchanged|intact|preserv\w*|discard\w*|omit\w*|bypass\w*|skip(?:s|ped)?|fail(?:s|ed)?)\b"
    r"|\b\w+(?:Error|Exception)\b", re.I)
RELATION = re.compile(
    r"\b(?:if|unless|until|when|otherwise|whereas|instead|because|therefore|before|after|"
    r"then|so that|both|only|every|each .+? (?:is|becomes|gets)|(?:higher|lower|greater|less) than)\b", re.I)


def completed(answer, code):
    if any(re.search(claim, answer, re.I) and not re.search(witness, code, re.I) for claim, witness in EFFECTS):
        return False
    return bool(EXPLICIT_RESULT.search(answer) or RELATION.search(answer))


class Grader(Balanced):
    def review(self, card, answer, findings):
        result = super().review(card, answer, findings)
        if result is None or result.label != "supported" or not self.last_probe.get("votes"):
            return result
        from .ondemand import lookup
        scopes = lookup(self.paths[card["repo"]], card["question"])
        code = "\n".join(scope["code"] for scope in scopes[:len(result.inspected)])
        if not completed(answer, code):
            result.label = "partial"
            result.raw = "the answer identifies a step but full outcome coverage is uncertain"
        return result
