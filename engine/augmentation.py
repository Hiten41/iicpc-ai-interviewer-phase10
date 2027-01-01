"""Optional study candidate. All inferences are over local, checked-in blobs."""
import os
import time
from pathlib import Path
from .evidence import Chunk,git
from .judge import Finding
from .study_sources import catalog,context,generate
from .checked_trace import Trace
from .value_grades import requested_call,verdict

class Grader:
    def __init__(self,system,repos):
        self.mode=os.environ.get("INTERVIEW_STUDY_MODE","trace")
        self.books={}
        self.cache={}
        self.sources={}
        self.system=system
        if self.mode=="off":return
        for repo in repos:
            paths=sorted({c.path for c in system.index.chunks if c.repo==repo["name"] and c.path.endswith(".py")})
            raw={}
            remaining=1_000_000
            for path in paths[:32]:
                data=git(repo["path"],["show","main:"+path],cap=192001)
                if not data or len(data)>min(192000,remaining):continue
                try:text=data.decode("utf8")
                except UnicodeError:continue
                raw[path]=text
                remaining-=len(data)
            if raw:
                self.sources[repo["name"]]=raw
                self.books[repo["name"]]=Trace(raw)
        judge = None
        if self.mode in {"reference", "both"} and os.getenv("INTERVIEW_WEIGHT") == "1.5b-q4":
            from .resident import load
            judge = system.resident or load(preparation=True)
        if judge:
            started=time.perf_counter()
            for card in system.cards:
                if len(self.cache)>=4 or time.perf_counter()-started>=60:break
                key=(card.get("repo"),card.get("question"))
                if key in self.cache or key[0] not in self.sources:continue
                source=context(self.reference_index(key[0]),key[1])
                if source:
                    result=generate(judge[0],key[1],source)
                    if result["reference"]:self.cache[key]=(result["reference"],source)

    def reference_index(self,repo):
        if not hasattr(self,"definitions"):self.definitions={}
        if repo not in self.definitions:self.definitions[repo]=catalog(self.sources[repo])
        return self.definitions[repo]

    def use_prepared(self,repo,items):
        """Replay a trusted preparation result only when its source matches these exact functions."""
        for q,entry in items.items():
            if not entry["reference"] or repo not in self.sources:continue
            sources=context(self.reference_index(repo),q)
            recorded=entry["sources"]
            if [(s["path"],s["span"],s["code"]) for s in sources] != [(s["path"],s["span"],s["code"]) for s in recorded]:continue
            self.cache[repo,q]=(entry["reference"],sources)

    def ranges(self,repo,spans):
        result=[]
        for path,a,b in spans:
            lines=self.sources[repo][path].splitlines()
            c=Chunk(repo,path,a,b,"","\n".join(lines[a-1:b]),(),())
            if not self.system.ledger.permits(dict(c.ref,quote=c.text)):return []
            result.append(c)
        return result

    def review(self,card,answer,findings):
        import re
        from .assessment import summarize
        repo,q=card.get("repo"),card["question"]
        if repo not in self.books:return None
        call=requested_call(q)
        if call and self.mode in {"trace","both"}:
            proof=self.books[repo].evaluate(call)
            label=verdict(proof,answer)
            if label is not None:
                spans=[]
                for p,n in proof["lines"]:
                    if spans and spans[-1][0]==p and spans[-1][2]==n-1:spans[-1][2]=n
                    else:spans.append([p,n,n])
                inspected=self.ranges(repo,spans)
                if inspected:
                    return Finding("supported" if label=="correct" else "contradicted",answer,inspected[-1],
                        inspected[-1].text.strip().splitlines()[-1][:180],"bounded evaluation of the stated call",tuple(inspected))
        if self.mode not in {"reference","both"} or (repo,q) not in self.cache or not self.system.model:return None
        if summarize(findings) in {"proposal","personal"} or re.search(
                r"\b(?:I|we)\s+(?:would|could|might|am unsure|do not know|don't know|implemented|wrote|built|authored)\b",answer,re.I):return None
        # Independently established local contradictions or operation proofs take precedence.
        if any(f.inspected and f.label in {"supported","contradicted"} for f in findings):return None
        ref,source=self.cache[repo,q]
        inspected=self.ranges(repo,[(s["path"],*s["span"]) for s in source])
        if not inspected:return None
        f,b,conditioned=self.system.model.infer([(ref,answer),(answer,ref),(q+" "+ref,q+" "+answer)])
        t=.93
        if min(f["entailment"],b["entailment"])>=t:label="supported"
        elif min(f["contradiction"],conditioned["contradiction"])>=t:label="contradicted"
        elif max(f["entailment"],b["entailment"])>=t:label="partial"
        else:return None
        c=inspected[0]
        return Finding(label,answer,c,c.text.strip().splitlines()[0],"comparison with source-derived prepared reference",tuple(inspected))
