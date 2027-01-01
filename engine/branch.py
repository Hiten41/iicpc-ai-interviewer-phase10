"""Recognize a narrow question about a branch outcome and compare complete answer claims."""
import ast
import re

EMPTY = {"empty string": "", "empty list": [], "empty tuple": (), "empty dictionary": {},
         "empty mapping": {}, "empty set": set(), "empty bytes": b""}
TYPES = {"string": "str", "integer": "int", "list": "list", "tuple": "tuple", "dictionary": "dict",
         "boolean": "bool", "bytes": "bytes"}
NUMBERS = dict(zip(("zero","one","two","three","four","five"),range(6)))

def fact(text, params):
    text = text.strip(" .?").lower()
    prefix = r"(?:(?:the |an? )?(?:argument|input|value|parameter)(?: called)? )?"
    for name in params:
        aliases = [name.lower()]
        if len(params) == 1:
            aliases += ["the input","the argument","the value","the parameter","it"]
        for alias in aliases:
            m = re.fullmatch(prefix + re.escape(alias) + r" (?:is|equals|is set to|is passed as) (.+)", text)
            if m:
                text, param = m[1], name
                break
        else: continue
        break
    else:
        if len(params) != 1: return None
        param = params[0]
    text = re.sub(r"^(?:an?|the) ", "", text)
    if text in ("none","null"): return param, "value", None
    if text in ("true","false"): return param, "value", text=="true"
    if text in EMPTY: return param, "value", EMPTY[text]
    if text in TYPES: return param, "type", TYPES[text]
    if text in NUMBERS: return param, "value", NUMBERS[text]
    if re.fullmatch(r"-?\d{1,6}", text): return param, "value", int(text)
    return None

def resolve_test(node, given):
    name,kind,value = given
    def named(n): return isinstance(n,ast.Name) and n.id==name
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Not):
        inner=resolve_test(node.operand,given)
        return None if inner is None else not inner
    if named(node) and kind=="value": return bool(value)
    if isinstance(node,ast.Compare) and len(node.ops)==1 and named(node.left) and kind=="value":
        right=node.comparators[0]
        if isinstance(right,ast.Constant):
            if isinstance(node.ops[0],ast.Is) and right.value is None:return value is None
            if isinstance(node.ops[0],ast.IsNot) and right.value is None:return value is not None
            if isinstance(node.ops[0],ast.Eq):return value==right.value
            if isinstance(node.ops[0],ast.NotEq):return value!=right.value
    return None

def behavior(stmts, given, params):
    for node in stmts:
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):continue
        if isinstance(node,ast.Pass):continue
        if isinstance(node,ast.If):
            choice=resolve_test(node.test,given)
            if choice is None:return None
            selected=node.body if choice else node.orelse
            if not selected:continue
            return behavior(selected,given,params)
        if isinstance(node,ast.Return):
            expr=node.value
            if expr is None:return ("value",None)
            if isinstance(expr,ast.Name) and expr.id in params:
                if expr.id==given[0] and given[1]=="value":return ("value",given[2])
                return ("parameter",expr.id)
            try: value=ast.literal_eval(expr)
            except (ValueError,TypeError):return None
            return ("value",value)
        if isinstance(node,ast.Raise) and isinstance(node.exc,ast.Call) and isinstance(node.exc.func,ast.Name):
            if all(isinstance(a,ast.Constant) for a in node.exc.args) and not node.exc.keywords:
                return ("error",node.exc.func.id)
        return None
    return None

def parse_outcome(answer,params):
    s=answer.strip().rstrip(".").replace(chr(96),"")
    err=re.fullmatch(r"(?:(?:it|the function|this|the call) )?(?:raises?|throws?|signals?) (?:an? )?(\w+(?:Error|Exception))",s,re.I)
    if err:return ("error",err[1].lower())
    s=re.sub(r"^(?:(?:it|the function|this|the call) (?:returns|produces|gives back)|returns?|you (?:get|receive)|(?:its |the )?(?:return value|result|output) (?:is|will be))\s+","",s,flags=re.I)
    s=re.sub(r"\s+(?:is returned|comes back|is returned unchanged)$","",s,flags=re.I)
    words=re.sub(r"^(?:an?|the) ","",s.lower())
    if words in ("none","null","none value","null value","nothing"):return ("value",None)
    if words in ("true","false"):return ("value",words=="true")
    if words in EMPTY:return ("value",EMPTY[words])
    if words in NUMBERS:return ("value",NUMBERS[words])
    for name in params:
        if s.lower() in (name.lower(),name.lower()+" unchanged"):return ("parameter",name)
    try:return ("value",ast.literal_eval(s))
    except (ValueError,SyntaxError,TypeError):return None

def compare(source,question,answer):
    if len(answer)>240 or len(question)>350:return None
    fn=ast.parse(source["code"]).body[0]
    if not isinstance(fn,ast.FunctionDef) or fn.decorator_list:return None
    params=[a.arg for a in fn.args.posonlyargs+fn.args.args+fn.args.kwonlyargs]
    name=re.escape(fn.name)
    forms=[
        rf"what (?:does|will) {name} (?:return|do) (?:if|when|for|given) (.+)",
        rf"(?:in {name},? )?what happens (?:in {name} )?(?:if|when) (.+)",
        rf"how does {name} handle (.+)",
        rf"(?:when|if) (.+?), what does {name} return",
    ]
    q=question.strip().replace(chr(96),"").rstrip("?")
    if not re.search(r"\b"+name+r"\b",q):return None
    for pattern in forms:
        m=re.fullmatch(pattern,q,re.I)
        if m:break
    else:return None
    given=fact(m[1],params)
    if not given:return None
    reference=behavior(fn.body,given,params)
    claim=parse_outcome(answer,params)
    if not reference or not claim:return None
    if reference[0]=="error":reference=("error",reference[1].lower())
    # Different parameter names need not imply distinct run-time values.
    if "parameter" in (claim[0],reference[0]) and claim!=reference:return None
    if reference[0]=="value" and claim[0]=="value":
        from .value_grades import equal
        same=equal(reference[1],claim[1])
    else:same=reference==claim
    return "supported" if same else "contradicted"
