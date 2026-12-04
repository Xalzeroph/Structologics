"""Immutable, hash-consed structural DAG and syntactic anti-unification.

Lean owns all mathematical truth. A pattern is a candidate, not a theorem.
"""
from dataclasses import dataclass
from hashlib import blake2b
import json

@dataclass(frozen=True, slots=True)
class Node:
    kind: str
    label: str
    children: tuple[int,...] = ()

@dataclass(frozen=True, slots=True)
class Graph:
    nodes: tuple[Node,...]
    roots: tuple[int,...]
    locals: tuple[str,...] = ()

    def wire(self):
        return dict(nodes=[[n.kind,n.label,list(n.children)] for n in self.nodes],roots=list(self.roots),locals=list(self.locals))

    @classmethod
    def from_wire(cls,x):
        return cls(tuple(Node(k,v,tuple(c)) for k,v,c in x["nodes"]),tuple(x["roots"]),tuple(x.get("locals",())))

    def features(self):
        return tuple(dict.fromkeys(blake2b((n.kind+":"+n.label.split(":",1)[0] if n.kind=="const" else n.kind+":"+n.label).encode(),digest_size=8).hexdigest() for n in self.nodes if n.kind in ("const","sort","forall","app","proj","lit")))

class Builder:
    def __init__(self):
        self.nodes=[]
        self.index={}
    def add(self,kind,label="",children=()):
        node=Node(kind,label,tuple(children))
        if node not in self.index:
            self.index[node]=len(self.nodes)
            self.nodes.append(node)
        return self.index[node]
    def graph(self,roots,locals=()):
        return Graph(tuple(self.nodes),tuple(roots),tuple(locals))

def anti_unify(a:Graph,ai:int,b:Graph,bi:int):
    """First-order syntactic least general generalization, preserving ordered roles.

    Not higher-order dependent type anti-unification. Binder and context identity
    are opaque labels. Every abstraction requires independent formal validation.
    """
    out=Builder(); memo={}; holes={}
    def visit(i,j):
        key=(i,j)
        if key in memo:return memo[key]
        x,y=a.nodes[i],b.nodes[j]
        if x.kind==y.kind and x.label==y.label and len(x.children)==len(y.children):
            children=tuple(visit(u,v) for u,v in zip(x.children,y.children))
            result=out.add(x.kind,x.label,children)
        else:
            hole=len(holes)
            holes[hole]=(i,j)
            result=out.add("hole",str(hole))
        memo[key]=result
        return result
    root=visit(ai,bi)
    return out.graph((root,)),holes

def pattern_signature(graph):
    return json.dumps(graph.wire(),ensure_ascii=False,separators=(",",":"))

def sample_graph():
    b=Builder()
    p=b.add("const","P")
    h=b.add("local","h",(p,))
    g=b.add("goal","g",(p,h))
    return b.graph((g,),("h",))
