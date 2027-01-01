"""Compare complete literal result claims with a source trace."""
import ast
import re

def requested_call(question):
    m=re.fullmatch(r"(?:What (?:does|will) (.+) return|What (?:value|result) is returned by (.+)|What is the result of (.+))\?",question.strip(),re.I)
    return next((s for s in m.groups() if s is not None),None) if m else None

def claimed_value(answer):
    text=answer.strip().removesuffix(".")
    m=re.fullmatch(r"(?:it (?:returns|produces|yields|evaluates to)|the (?:result|output|return value) is|you get)\s+(.+)",text,re.I)
    value=m[1] if m else text
    words={"true":"True","false":"False","none":"None","nothing":"None","zero":"0","one":"1","the empty string":"''",
           "an empty list":"[]","an empty tuple":"()","an empty dictionary":"{}"}
    if len(value)>200:return False,None
    try:
        return True,ast.literal_eval(words.get(value.lower(),value))
    except (ValueError,SyntaxError,RecursionError):return False,None

def equal(a,b):
    if type(a) is not type(b):return False
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(i,j) for i,j in zip(a,b))
    if isinstance(a,dict):return len(a)==len(b) and all(any(equal(k,l) and equal(v,w) for l,w in b.items()) for k,v in a.items())
    return a==b

def verdict(trace,answer):
    valid,value=claimed_value(answer)
    if trace is None or not valid:return None
    return "correct" if equal(value,ast.literal_eval(trace["value"])) else "incorrect"
