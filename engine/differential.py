"""Use a source mutation as a negative control before accepting a free-form explanation."""
import ast
import copy
import json
import time
from .reader import Grader as Parent,ask
from .ondemand import lookup
from .judge import Finding

def alternative(source):
    try:fn=ast.parse(source).body[0]
    except (ValueError,SyntaxError,IndexError):return None
    for n in ast.walk(fn):
        if isinstance(n,(ast.If,ast.IfExp)):
            n.test=ast.UnaryOp(op=ast.Not(),operand=n.test)
            return ast.unparse(ast.fix_missing_locations(fn))
        if isinstance(n,ast.Compare) and len(n.ops)==1:
            opposite={ast.In:ast.NotIn,ast.NotIn:ast.In,ast.Eq:ast.NotEq,ast.NotEq:ast.Eq,
                      ast.Lt:ast.GtE,ast.Gt:ast.LtE,ast.Is:ast.IsNot,ast.IsNot:ast.Is}
            other=opposite.get(type(n.ops[0]))
            if other:
                n.ops[0]=other()
                return ast.unparse(fn)
    return None

def differential(server,q,a,scopes):
    original=scopes[0]["code"]
    mutant=alternative(original)
    helpers="\n".join(x["code"] for x in scopes[1:])
    if not mutant or len(original)+len(helpers)>2600 or len(a)>700:return []
    deadline=time.monotonic()+13
    votes=[]
    for code in (original,mutant):
        info=json.dumps(dict(code=code,helpers=helpers,question=q,answer=a),ensure_ascii=True).replace("<",r"\u003c")
        prompt=("<|im_start|>system\nDetermine whether a candidate explanation correctly and fully answers the question. "
                "Use only the provided Python implementation. Extra incorrect details invalidate the claim. Equivalent wording is fine. "
                "Give Y for fully correct and N otherwise.<|im_end|>\n<|im_start|>user\n"+info+
                "\nIs the answer fully correct?<|im_end|>\n<|im_start|>assistant\n")
        votes.append(ask(server,prompt,deadline-time.monotonic()))
        if len(votes)==1 and votes[0][0]!="Y":break
    return votes

class Grader(Parent):
    def review(self,card,answer,findings):
        # Parent resolves the real checked-out ranges and tests structural outcomes.
        # Disable its independent model vote for this experimental candidate.
        server=self.reader
        self.reader=None
        try:base=super().review(card,answer,findings)
        finally:self.reader=server
        if base or not self.last_probe or not server:return base
        repo,q=card["repo"],card["question"]
        scopes=lookup(self.paths[repo],q)
        votes=differential(server[0],q,answer,scopes)
        self.last_probe["votes"]=votes
        if [v for v,_ in votes]!=["Y","N"] or min(p for _,p in votes)<float(self.policy):return None
        inspected=[]
        for s in scopes:
            p=s["path"];a,b=s["span"]
            from .evidence import Chunk
            c=Chunk(repo,p,a,b,"","\n".join(self.snapshots[repo][p].splitlines()[a-1:b]),(),())
            if not self.system.ledger.permits(dict(c.ref,quote=c.text)):return None
            inspected.append(c)
        return Finding("supported",answer,inspected[0],inspected[0].text.strip().splitlines()[0],
                       "supported by the original implementation and rejected for an altered implementation",tuple(inspected))
