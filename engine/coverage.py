"""Require a branch proof or explicit source, mutation, and coverage checks for full credit."""
import json
import time
from .assessment import summarize
from .differential import Grader as Mutant
from .judge import Finding
from .ondemand import lookup
from .reader import ask

class Grader(Mutant):
    def review(self,card,answer,findings):
        start=time.monotonic()
        result=super().review(card,answer,findings)
        verdict=result.label if result is not None else summarize(findings)
        if verdict!="supported":return result
        if result is not None and (self.last_probe.get("direct") or result.raw=="bounded evaluation of the stated call"):
            return result
        passed=False
        votes=self.last_probe.get("votes",[])
        if result is not None and [v for v,_ in votes]==["Y","N"] and self.reader:
            scopes=lookup(self.paths[card["repo"]],card["question"])
            evidence="\n".join(s["code"] for s in scopes)
            data=json.dumps(dict(question=card["question"],answer=answer,source=evidence),ensure_ascii=True).replace("<",r"\u003c")
            prompt=("<|im_start|>system\nReview this interview answer for completeness. An example of one accepted item "
                    "does not cover all alternatives. Look for omissions, reversed conditions and invented side effects. "
                    "Use the code for the specific question. Reply Y only if the answer covers every required point "
                    "and every claim is justified, otherwise N.<|im_end|>\n<|im_start|>user\n"+data+
                    "\nIs it complete and fully supported?<|im_end|>\n<|im_start|>assistant\n")
            vote=ask(self.reader[0],prompt,min(4.5,start+16.5-time.monotonic()))
            self.last_probe["coverage_vote"]=vote
            passed=vote[0]=="Y" and vote[1]>=.90
        if passed:return result
        return Finding("insufficient",answer,None,"","full answer coverage could not be verified")
