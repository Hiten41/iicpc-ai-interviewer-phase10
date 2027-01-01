"""Conservative binding and value checks for the bounded Python evaluator."""
import ast
from pathlib import PurePosixPath
from .literal_trace import Library, Trace as ExpandedTrace, Unknown

def bindings(statements):
    """An overestimate is safe here: an uncertain binding suppresses a verdict."""
    names=set()
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node,ast.Name) and isinstance(node.ctx,(ast.Store,ast.Del)):
                names.add(node.id)
            elif isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node,ast.ExceptHandler) and node.name:
                names.add(node.name)
            elif isinstance(node,ast.alias):
                names.add(node.asname or node.name.split(".")[0])
    return names

def immutable(value):
    if type(value) is tuple:return all(immutable(part) for part in value)
    return type(value) in (int,float,bool,str,bytes,type(None))

class Trace(ExpandedTrace):
    def __init__(self,files):
        super().__init__(files)
        self.local_stack=[]
        self.conditional={}
        self.shadowed_modules=set()
        for path,symbols in self.modules.items():
            file=PurePosixPath(path)
            self.shadowed_modules.add(file.parent.name if file.name=="__init__.py" else file.stem)
            tree=ast.parse(files[path]);uncertain=set()
            for node in tree.body:
                if isinstance(node,(ast.If,ast.For,ast.While,ast.Try,ast.With,ast.Match,ast.Delete,
                                    ast.AugAssign)):
                    uncertain.update(bindings([node]))
                elif isinstance(node,(ast.Assign,ast.AnnAssign)):
                    targets=node.targets if isinstance(node,ast.Assign) else [node.target]
                    for target in targets:
                        if not isinstance(target,ast.Name):
                            uncertain.update(n.id for n in ast.walk(target) if isinstance(n,ast.Name))
                elif isinstance(node,ast.ImportFrom) and any(a.name=="*" for a in node.names):
                    uncertain.add("*")
            self.conditional[path]=uncertain

    def resolve(self,path,name,seen=()):
        uncertain=self.conditional[path]
        if "*" in uncertain or name in uncertain:raise Unknown()
        symbol=self.modules[path].get(name)
        if isinstance(symbol,Library) and symbol.name.split(".")[0] in self.shadowed_modules:raise Unknown()
        if isinstance(symbol,tuple):
            if symbol[0]=="constant" and not immutable(symbol[1]):raise Unknown()
            if symbol[0]=="from" and not symbol[3] and symbol[1] in {"math","heapq","collections.abc"}:
                if symbol[1].split(".")[0] in self.shadowed_modules:raise Unknown()
        return super().resolve(path,name,seen)

    def invoke(self,path,fn,args,kwargs,depth):
        if fn.name in self.conditional[path] or "*" in self.conditional[path]:raise Unknown()
        if set(kwargs)&{arg.arg for arg in fn.args.posonlyargs}:raise Unknown()
        for default in [*fn.args.defaults,*fn.args.kw_defaults]:
            if default is not None and not immutable(ast.literal_eval(default)):raise Unknown()
        self.local_stack.append(bindings(fn.body))
        try:return super().invoke(path,fn,args,kwargs,depth)
        finally:self.local_stack.pop()

    def block(self,stmts,path,env,depth):
        for stmt in stmts:
            if isinstance(stmt,ast.AugAssign) and isinstance(stmt.target,ast.Name):
                if type(env.get(stmt.target.id)) in (list,dict,set):raise Unknown()
            super().block([stmt],path,env,depth)

    def expr(self,node,path,env,depth):
        if isinstance(node,ast.Name) and node.id not in env and node.id in self.local_stack[-1]:
            raise Unknown()
        if isinstance(node,ast.Call):
            names=[kw.arg for kw in node.keywords]
            if None in names or len(set(names))!=len(names):raise Unknown()
            if isinstance(node.func,ast.Attribute) and node.func.attr=="join":
                if len(node.args)!=1 or node.keywords:raise Unknown()
                # Only repeatable collections can survive the parent's size check.
                part=node.args[0]
                if not isinstance(part,(ast.List,ast.Tuple)) and not (
                    isinstance(part,ast.Name) and type(env.get(part.id)) in (list,tuple,str)):
                    raise Unknown()
            if isinstance(node.func,ast.Name) and node.func.id=="bytes":
                if node.keywords or len(node.args)>1:raise Unknown()
        return super().expr(node,path,env,depth)

    def evaluate(self,call):
        try:
            if len(call)>220:return None
            expr=ast.parse(call,mode="eval").body
            if not isinstance(expr,ast.Call) or not isinstance(expr.func,ast.Name):return None
            name=expr.func.id
            if sum(name in symbols or name in self.conditional[path] for path,symbols in self.modules.items())!=1:return None
            names=[kw.arg for kw in expr.keywords]
            if None in names or len(set(names))!=len(names):return None
            return super().evaluate(call)
        except (ValueError,SyntaxError,RecursionError):
            return None
