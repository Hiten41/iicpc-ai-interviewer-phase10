"""A bounded interpreter for a subset of Python values and statements. No repository code is run."""
import ast
import builtins
import heapq
from collections.abc import Sequence
from dataclasses import dataclass
import math
import operator
import re
from pathlib import PurePosixPath

@dataclass(frozen=True)
class Library:
    name: str

LIBRARIES={"math":{"ceil":math.ceil,"floor":math.floor,"log":math.log,"isfinite":math.isfinite},
           "heapq":{"nlargest":heapq.nlargest,"nsmallest":heapq.nsmallest},
           "collections.abc":{"Sequence":Sequence}}

class Unknown(Exception):
    pass

class Return(Exception):
    pass

def bound(x):
    if type(x) in (str,bytes,list,tuple,dict,set,range) and len(x)>256:raise Unknown()
    if type(x) in (list,tuple,set,dict):
        pending=[x];seen=0
        while pending:
            v=pending.pop();seen+=1
            if seen>512:raise Unknown()
            if type(v) in (list,tuple,set):pending.extend(v)
            elif type(v) is dict:pending.extend(v.values());pending.extend(v.keys())
    if type(x) is int and x.bit_length()>128:raise Unknown()
    if type(x) is float and not math.isfinite(x):raise Unknown()
    return x

OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,
     ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.BitAnd:operator.and_,ast.BitOr:operator.or_}
CMP={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,
     ast.Gt:operator.gt,ast.GtE:operator.ge,ast.In:lambda a,b:a in b,ast.NotIn:lambda a,b:a not in b}
SAFE={f.__name__:f for f in [str,bytes,int,float,bool,list,tuple,dict,set,len,abs,min,max,sum,all,any,
                                  sorted,reversed,range,round,enumerate,zip,isinstance,iter,next,filter]}
EXC={f.__name__:f for f in [TypeError,ValueError,KeyError,IndexError,StopIteration,ZeroDivisionError]}
METHODS={str:set("lower upper title capitalize swapcase casefold strip lstrip rstrip split rsplit splitlines join replace startswith endswith find count isupper islower isalpha isdigit isalnum isspace center".split()),
         list:{"append","extend","count","index","copy","reverse"},tuple:{"count","index"},
         dict:{"get","values","keys","items","copy"},set:{"add","discard"}}

def strip_docs(files):
    result={}
    for p,text in files.items():
        lines=text.splitlines(keepends=True)
        try:tree=ast.parse(text)
        except SyntaxError:continue
        for n in ast.walk(tree):
            if isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)) and ast.get_docstring(n) is not None:
                st=n.body[0]
                for j in range(st.lineno-1,st.end_lineno):
                    lines[j]="\n"
                lines[st.lineno-1]=" "*st.col_offset+"pass\n"
        result[p]="".join(lines)
    return result

class Trace:
    def __init__(self,files):
        self.modules={}
        for p,text in files.items():
            if not p.endswith(".py") or len(text)>192000:continue
            try:tree=ast.parse(text)
            except (SyntaxError,ValueError):continue
            symbols={}
            for n in tree.body:
                if isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.AsyncFunctionDef)):
                    symbols[n.name]=n if isinstance(n,ast.FunctionDef) and not n.decorator_list else None
                elif isinstance(n,ast.ImportFrom):
                    for a in n.names:
                        symbols[a.asname or a.name]=("from",n.module or "",a.name,n.level)
                elif isinstance(n,(ast.Assign,ast.AnnAssign)):
                    names=n.targets if isinstance(n,ast.Assign) else [n.target]
                    for a in names:
                        if isinstance(a,ast.Name):
                            try:symbols[a.id]=("constant",bound(ast.literal_eval(n.value)))
                            except (ValueError,TypeError,Unknown):symbols[a.id]=None
                elif isinstance(n,ast.Import):
                    for a in n.names:symbols[a.asname or a.name.split(".")[0]]=Library(a.name) if a.name in LIBRARIES else None
            self.modules[p]=symbols

    def resolve(self,path,name,seen=()):
        if len(seen)>4 or (path,name) in seen:raise Unknown()
        if name not in self.modules[path]:
            if name in SAFE:return SAFE[name]
            raise Unknown()
        item=self.modules[path][name]
        if isinstance(item,Library):return item
        if isinstance(item,ast.FunctionDef):return ("function",path,item)
        if isinstance(item,tuple) and item[0]=="constant":return item[1]
        if isinstance(item,tuple) and item[0]=="from":
            _,module,key,level=item
            if not level and key in LIBRARIES.get(module,{}):return LIBRARIES[module][key]
            if level:
                parent=PurePosixPath(path).parent
                for _ in range(level-1):parent=parent.parent
                stem=(parent/module.replace(".","/")).as_posix()
                matches=[p for p in self.modules if p in (stem+".py",stem+"/__init__.py")]
            else:
                suffix=module.replace(".","/")
                matches=[p for p in self.modules if ("/"+p).endswith(("/"+suffix+".py","/"+suffix+"/__init__.py"))]
            if len(matches)==1:return self.resolve(matches[0],key,(*seen,(path,name)))
        raise Unknown()

    def tick(self):
        self.steps+=1
        if self.steps>2000:raise Unknown()

    def invoke(self,path,fn,args,kwargs,depth):
        if depth>6 or fn.args.vararg or fn.args.kwarg or fn.decorator_list:raise Unknown()
        params=fn.args
        names=[v.arg for v in params.posonlyargs+params.args]
        if len(args)>len(names) or set(kwargs)&set(names[:len(args)]) or set(kwargs)-set(names+[x.arg for x in params.kwonlyargs]):raise Unknown()
        env=dict(zip(names,args));env.update(kwargs)
        for arg,default in zip(names[len(names)-len(params.defaults):],params.defaults):
            if arg not in env:env[arg]=bound(ast.literal_eval(default))
        for arg,default in zip(params.kwonlyargs,params.kw_defaults):
            if arg.arg not in env:
                if default is None:raise Unknown()
                env[arg.arg]=bound(ast.literal_eval(default))
        if set(names)-env.keys():raise Unknown()
        if any(isinstance(n,(ast.Global,ast.Nonlocal,ast.Yield,ast.YieldFrom)) for n in ast.walk(fn)):raise Unknown()
        try:self.block(fn.body,path,env,depth)
        except Return as r:return r.args[0]
        return None

    def bind(self,n,v,env):
        if isinstance(n,ast.Name):env[n.id]=v
        elif isinstance(n,(ast.Tuple,ast.List)) and len(n.elts)==len(v):
            for k,x in zip(n.elts,v):self.bind(k,x,env)
        else:raise Unknown()

    def block(self,stmts,path,env,depth):
        ex=lambda n:self.expr(n,path,env,depth)
        for n in stmts:
            self.tick();self.lines.add((path,n.lineno))
            if isinstance(n,ast.Return):raise Return(ex(n.value) if n.value else None)
            elif isinstance(n,(ast.Assign,ast.AnnAssign)):
                v=ex(n.value)
                for t in n.targets if isinstance(n,ast.Assign) else [n.target]:
                    if isinstance(t,ast.Subscript) and isinstance(t.value,ast.Name):
                        obj=ex(t.value)
                        if type(obj) not in (list,dict):raise Unknown()
                        obj[ex(t.slice)]=v
                        bound(obj)
                    else:self.bind(t,v,env)
            elif isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Name):
                env[n.target.id]=self.binary(n.op,ex(n.target),ex(n.value))
            elif isinstance(n,ast.If):self.block(n.body if ex(n.test) else n.orelse,path,env,depth)
            elif isinstance(n,ast.For):
                for v in ex(n.iter):
                    self.tick();self.bind(n.target,v,env);self.block(n.body,path,env,depth)
                self.block(n.orelse,path,env,depth)
            elif isinstance(n,ast.Try) and not n.finalbody:
                try:self.block(n.body,path,env,depth)
                except (TypeError,ValueError,KeyError,IndexError,StopIteration,ZeroDivisionError) as err:
                    for h in n.handlers:
                        types=h.type.elts if isinstance(h.type,ast.Tuple) else [h.type]
                        if any(not isinstance(t,ast.Name) or t.id not in EXC for t in types):raise Unknown()
                        if isinstance(err,tuple(EXC[t.id] for t in types)):
                            if h.name:raise Unknown()
                            self.block(h.body,path,env,depth);break
                    else:raise
                else:self.block(n.orelse,path,env,depth)
            elif isinstance(n,ast.Expr):ex(n.value)
            elif not isinstance(n,ast.Pass):raise Unknown()

    def binary(self,op,a,b):
        if isinstance(op,ast.Mult) and ((type(a) in (str,list,tuple,bytes) and type(b) is int and len(a)*b>256) or
             (type(b) in (str,list,tuple,bytes) and type(a) is int and len(b)*a>256)):raise Unknown()
        if isinstance(op,ast.Pow):
            if type(b) is not int or abs(b)>32 or type(a) not in (int,float) or abs(a)>10000:raise Unknown()
            return bound(a**b)
        if isinstance(op,ast.Mod) and isinstance(a,(str,bytes)):
            if type(a) is bytes or type(b) not in (int,float,str):raise Unknown()
            pieces=re.findall(r"%(?:\.(?:[0-9]|1[0-2]))?[dfs]",a)
            if len(pieces)!=1 or "%" in a.replace(pieces[0],"",1):raise Unknown()
            return bound(a%b)
        if type(op) not in OPS:raise Unknown()
        return bound(OPS[type(op)](a,b))

    def expr(self,n,path,env,depth):
        self.tick()
        ex=lambda child:self.expr(child,path,env,depth)
        if isinstance(n,ast.Constant):return bound(n.value)
        if isinstance(n,ast.Name):return env[n.id] if n.id in env else self.resolve(path,n.id)
        if isinstance(n,(ast.List,ast.Tuple,ast.Set)):
            return bound({ast.List:list,ast.Tuple:tuple,ast.Set:set}[type(n)](ex(x) for x in n.elts))
        if isinstance(n,ast.Dict):return bound({ex(k):ex(v) for k,v in zip(n.keys,n.values)})
        if isinstance(n,ast.BinOp):return self.binary(n.op,ex(n.left),ex(n.right))
        if isinstance(n,ast.Subscript):return ex(n.value)[ex(n.slice)]
        if isinstance(n,ast.Slice):return slice(*(None if v is None else ex(v) for v in (n.lower,n.upper,n.step)))
        if isinstance(n,ast.UnaryOp):
            v=ex(n.operand)
            if isinstance(n.op,ast.Not):return not v
            if isinstance(n.op,ast.USub):return -v
            if isinstance(n.op,ast.UAdd):return +v
        if isinstance(n,ast.IfExp):return ex(n.body if ex(n.test) else n.orelse)
        if isinstance(n,ast.BoolOp):
            for child in n.values:
                v=ex(child)
                if bool(v)==isinstance(n.op,ast.Or):break
            return v
        if isinstance(n,ast.Compare):
            a=ex(n.left)
            for op,other in zip(n.ops,n.comparators):
                b=ex(other)
                if isinstance(op,(ast.Is,ast.IsNot)):
                    if type(a) is type(b) and type(a) not in (bool,type(None),list,dict,set):raise Unknown()
                    yes=(a is b)==isinstance(op,ast.Is)
                else:
                    if type(op) not in CMP:raise Unknown()
                    yes=CMP[type(op)](a,b)
                if not yes:return False
                a=b
            return True
        if isinstance(n,ast.ListComp) and len(n.generators)==1:
            gen=n.generators[0];local=env.copy();out=[]
            for v in ex(gen.iter):
                self.tick();self.bind(gen.target,v,local)
                if all(self.expr(c,path,local,depth) for c in gen.ifs):out.append(self.expr(n.elt,path,local,depth))
                bound(out)
            return out
        if isinstance(n,ast.Attribute):
            obj=ex(n.value)
            if isinstance(obj,Library) and n.attr in LIBRARIES[obj.name]:return LIBRARIES[obj.name][n.attr]
            raise Unknown()
        if isinstance(n,ast.Call):
            args=[ex(x) for x in n.args];kw={x.arg:ex(x.value) for x in n.keywords}
            if None in kw:raise Unknown()
            if isinstance(n.func,ast.Attribute):
                obj=ex(n.func.value);name=n.func.attr
                if isinstance(obj,Library):
                    if name not in LIBRARIES[obj.name] or kw.get("key") is not None:raise Unknown()
                    return bound(LIBRARIES[obj.name][name](*args,**kw))
                if type(obj) is bytes and name=="decode":
                    if kw or len(args)>2 or (args and args[0] not in ("utf-8","ascii","latin-1")) or (len(args)>1 and args[1] not in ("strict","replace","ignore")):raise Unknown()
                    return bound(obj.decode(*args))
                if name not in METHODS.get(type(obj),set()):raise Unknown()
                if name=="center" and args and args[0]>256:raise Unknown()
                if name=="join" and args and sum(len(x)+len(obj) for x in args[0])>256:raise Unknown()
                result=getattr(obj,name)(*args,**kw)
                bound(obj)
                return bound(result)
            target=ex(n.func)
            if isinstance(target,tuple) and len(target)==3 and target[0]=="function" and isinstance(target[2],ast.FunctionDef):
                return self.invoke(target[1],target[2],args,kw,depth+1)
            if not any(target is f for f in [*SAFE.values(),*(f for lib in LIBRARIES.values() for f in lib.values())]):raise Unknown()
            if target is bytes and args and type(args[0]) is int and args[0]>256:raise Unknown()
            if target is filter and args[0] is not None:raise Unknown()
            if "key" in kw and kw["key"] is not None:raise Unknown()
            if target is iter and len(args)!=1:raise Unknown()
            return bound(target(*args,**kw))
        raise Unknown()

    def evaluate(self,call):
        self.steps=0;self.lines=set()
        try:
            if len(call)>220:return None
            n=ast.parse(call,mode="eval").body
            if not isinstance(n,ast.Call) or not isinstance(n.func,ast.Name):return None
            paths=[p for p,defs in self.modules.items() if isinstance(defs.get(n.func.id),ast.FunctionDef)]
            if len(paths)!=1:return None
            path=paths[0]
            args=[bound(ast.literal_eval(a)) for a in n.args]
            kwargs={k.arg:bound(ast.literal_eval(k.value)) for k in n.keywords}
            if None in kwargs:return None
            value=self.invoke(path,self.modules[path][n.func.id],args,kwargs,0)
            bound(value)
            text=repr(value)
            if len(text)>200 or type(value) not in (bool,str,int,float,list,tuple,dict,type(None)):return None
            check=ast.literal_eval(text)
            if check!=value:return None
            return dict(value=text,lines=sorted(self.lines),steps=self.steps)
        except (Unknown,TypeError,ValueError,IndexError,KeyError,AttributeError,OverflowError,StopIteration,ZeroDivisionError,RecursionError,SyntaxError):
            return None
