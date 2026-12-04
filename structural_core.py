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

    def telescope(self, index):
        """Syntactic domain telescope and codomain of a native function type."""
        domains=[]
        while self.nodes[index].kind == "forall":
            domain,index=self.nodes[index].children
            domains.append(domain)
        return tuple(domains),index

    def with_premises(self, premises):
        """Share expression nodes, while isolating context-local identities."""
        if not premises:
            return self
        builder=Builder()
        builder.nodes=list(self.nodes)
        builder.index={node:i for i,node in enumerate(builder.nodes)}
        roots=list(self.roots)
        for name, graph in premises:
            mapping=[]
            for node in graph.nodes:
                label=node.label
                if node.kind=="local":
                    display,_,identity=label.partition(":")
                    label=f"{name}/{display}:{name}/{identity}"
                elif node.kind in ("fvar","mvar","goal"):
                    label=f"{name}/{label}"
                mapping.append(builder.add(node.kind,label,
                                           tuple(mapping[c] for c in node.children)))
            roots.append(builder.add("premise",name,tuple(mapping[r] for r in graph.roots)))
        return builder.graph(roots,self.locals)

    def closed_nodes(self):
        """Bottom-up scope requirements; -1 denotes free or metavariable use."""
        scope=[]
        for node in self.nodes:
            children=tuple(scope[i] for i in node.children)
            if node.kind in ("fvar","mvar") or -1 in children:
                required=-1
            elif node.kind=="bvar":
                required=int(node.label)+1
            elif node.kind in ("forall","lam"):
                required=max(children[0],children[1]-1)
            elif node.kind=="let":
                required=max(children[0],children[1],children[2]-1)
            else:
                required=max(children,default=0)
            scope.append(required)
        return tuple(n==0 for n in scope)

    def shapes(self):
        """Compute each structural fingerprint once in topological DAG order."""
        shapes=[]
        for node in self.nodes:
            shapes.append(shape_digest(node,shapes))
        return shapes

    def features(self):
        """Linear DAG shape and symbol indexing, invariant to local names."""
        result={}
        for node,digest in zip(self.nodes,self.shapes()):
            result.setdefault(digest.hex(),None)
            if node.kind=="const":
                result.setdefault(blake2b(structural_label(node).encode(),digest_size=8).hexdigest(),None)
        return tuple(result)


def structural_label(node):
    if node.kind in ("lam","forall","let"):
        return node.label.rsplit(":",1)[-1]
    if node.kind=="const":
        return node.label.split(":",1)[0]
    if node.kind in ("local","goal","premise"):
        return ""
    return node.label

def shape_digest(node, child_shapes):
    """Single structural fingerprint authority for live graphs and catalogs."""
    shape=blake2b(digest_size=8)
    shape.update(node.kind.encode())
    shape.update(b"\x00")
    if node.kind not in ("const","fvar","mvar","local","goal","premise"):
        shape.update(structural_label(node).encode())
    for child in node.children:
        shape.update(child_shapes[child])
    return shape.digest()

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
        if x.kind==y.kind and (x.label==y.label or (x.kind in ("lam","forall","let") and structural_label(x)==structural_label(y))) and len(x.children)==len(y.children):
            children=tuple(visit(u,v) for u,v in zip(x.children,y.children))
            result=out.add(x.kind,structural_label(x) if x.kind in ("lam","forall","let") else x.label,children)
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
