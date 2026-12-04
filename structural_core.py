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

    def restrict(self, roots):
        """Project a finite dependency-closed view, preserving exact identity."""
        roots = tuple(roots)
        needed, pending = set(), list(roots)
        while pending:
            i = pending.pop()
            if i not in needed:
                needed.add(i)
                pending.extend(self.nodes[i].children)
        builder, mapping = Builder(), {}
        for i, node in enumerate(self.nodes):
            if i in needed:
                mapping[i] = builder.add(node.kind, node.label,
                                         tuple(mapping[c] for c in node.children))
        return builder.graph(tuple(mapping[r] for r in roots))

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

class CellIndex:
    """Derived collision-free contextual identities shared by a branch prefix.

    Interning uses exact tuple equality. Child IDs are already interned, so
    construction and alignment are linear in the represented nodes/incidences.
    The index is append-only; branches may share it without sharing mutable H.
    """
    __slots__ = ("keys",)

    def __init__(self):
        self.keys = {}

    def intern(self, key):
        return self.keys.setdefault(key, len(self.keys))

    def graph(self, graph):
        base, counts = [], {}
        for node in graph.nodes:
            key = self.intern(("node", node.kind, node.label,
                               tuple(base[c] for c in node.children)))
            base.append(key)
            counts[key] = counts.get(key, 0) + 1
        duplicates = {i: [] for i, key in enumerate(base) if counts[key] > 1}
        if not duplicates:
            return base
        for i, node in enumerate(graph.nodes):
            for slot, child in enumerate(node.children):
                if child in duplicates:
                    duplicates[child].append((base[i], slot))
        seen = {}
        for i, owners in duplicates.items():
            owner = (base[i], tuple(owners))
            ordinal = seen.get(owner, 0)
            seen[owner] = ordinal + 1
            base[i] = self.intern(("occurrence", owner, ordinal))
        return base

@dataclass(frozen=True, slots=True)
class Program:
    """One open contextual constructor for native terms and neural circuits.

    Native typing is Lean-owned. Circuit descriptors use the shared learned
    value-path matrices, exact source references and explicitly bound domains.
    """
    tokens: tuple = ()
    pending: tuple = (("term", 0),)
    kind: str = "native"

    @classmethod
    def operator(cls):
        return cls((), (("operator", 0),), "operator")

    @staticmethod
    def slots(kind, d):
        term, nested, num = ("term", d), ("term", d+1), ("number", d)
        op, bound, domain = ("operator", d), ("operator", d+1), ("domain", d)
        return {
            "app": (term, term), "lambda": (nested,),
            "typed_lambda": (term, nested), "forall": (term, nested),
            "let": (term, nested), "typed_let": (term, term, nested),
            "sort": (num,), "literal": (num,), "projection": (term, num),
            "decimal": (num,), "map": (op,), "map_bound": (op,),
            "merge": (op, op), "bind": (domain, bound), "union": (domain, domain),
        }.get(kind, ())

    def choices(self, graph):
        mode, depth = self.pending[0]
        if mode == "number":
            return tuple(f"emit {op} {digit}" for op in ("digit", "decimal") for digit in range(10))
        if mode == "domain":
            return ("emit union", *(f"emit domain {i}" for i in range(len(graph.nodes))))
        if mode == "operator":
            return ("emit merge", "emit bind",
                    *(f"emit {op} {i}" for op in ("source", "map")
                      for i in range(len(graph.nodes))),
                    *(f"emit {op} {i}" for op in ("source_bound", "map_bound")
                      for i in range(depth)))
        choices = ["emit " + op for op in (
            "app", "lambda", "typed_lambda", "forall", "let", "typed_let",
            "sort", "literal", "projection")]
        if self.tokens:
            choices.append("emit hole")
        choices.extend(f"emit local {i}" for i in range(len(graph.locals)))
        choices.extend(f"emit bound {i}" for i in range(depth))
        names = dict.fromkeys(
            n.label.split(":", 1)[0] if n.kind == "const" else n.label
            for n in graph.nodes if n.kind in ("const", "premise", "declaration"))
        choices.extend("emit constant " + name for name in names if name)
        return tuple(choices)

    def emit(self, action):
        _, _, atom = action.partition(" ")
        kind, _, value = atom.partition(" ")
        _, d = self.pending[0]
        return Program(self.tokens + ((kind, value, d),),
                       self.slots(kind, d) + self.pending[1:], self.kind)

    def observe(self, graph, install=False):
        b = Builder()
        b.nodes = list(graph.nodes)
        b.index = {n: i for i, n in enumerate(graph.nodes)}
        locals_ = graph.nodes[graph.roots[0]].children[1:]
        constants = {}
        for i, node in enumerate(graph.nodes):
            if node.kind in ("const", "premise", "declaration"):
                name = node.label.split(":", 1)[0] if node.kind == "const" else node.label
                constants.setdefault(name, i)
        # The exact tree retains ordered operands, not just a flat token bag.
        stack = [b.add("pending_slot", f"{mode}:{depth}")
                 for mode, depth in reversed(self.pending)]
        for kind, value, depth in reversed(self.tokens):
            children = tuple(stack.pop() for _ in self.slots(kind, depth))
            if self.kind == "operator":
                refs = (int(value),) if kind in ("source", "map", "domain") else ()
                label = value if kind in ("source_bound", "map_bound") else ""
                stack.append(b.add("cog_" + kind, label, refs + children))
            else:
                refs = ((locals_[int(value)],) if kind == "local" else
                        (constants[value],) if kind == "constant" and value in constants else ())
                node_kind = "app" if kind == "app" else "syntax"
                label = f"{kind}:{depth}" if refs else f"{kind}:{value}:{depth}"
                stack.append(b.add(node_kind, label, refs + children))
        root = b.add("cognitive" if install else "program", self.kind, (stack.pop(),))
        return b.graph(tuple(dict.fromkeys((*graph.roots, root))), graph.locals)

    def submission(self, graph, step):
        """Submit an ordinary term, or open a native subgoal for a conjecture.

        A probe is an actual proof obligation; its addition is not evidence
        that its statement holds. Lean owns the resulting continuation.
        """
        term = self.render()
        if self.kind == "native":
            return "refine " + term
        name = f"sl_probe_{step}"
        names = set(graph.locals)
        while name in names:
            name += "_"
        if self.kind == "discovery":
            return f"sl_discover {name} := {term}"
        if self.kind == "refutation":
            term = f"Not ({term})"
        return f"sl_probe {name} : {term}"

    def render(self):
        """Linear output traversal of a complete finite native prefix."""
        tokens = iter(self.tokens)
        output, stack = [], [None]
        while stack:
            part = stack.pop()
            if part is not None:
                output.append(part)
                continue
            op, value, depth = next(tokens)
            binder = f"sl_b{depth}"
            pieces = {
                "app": ("(", None, " ", None, ")"),
                "lambda": (f"(fun {binder} => ", None, ")"),
                "typed_lambda": (f"(fun ({binder} : ", None, ") => ", None, ")"),
                "forall": (f"(forall ({binder} : ", None, "), ", None, ")"),
                "let": (f"(let {binder} := ", None, "; ", None, ")"),
                "typed_let": (f"(let {binder} : ", None, " := ", None, "; ", None, ")"),
                "sort": ("(Sort ", None, ")"),
                "literal": ("(", None, ")"),
                "projection": ("(", None, ").", None),
                "decimal": (value, None),
                "digit": (value,), "hole": ("?_",),
                "local": (f"(sl_local {value})",),
                "bound": (f"sl_b{value}",), "constant": (value,),
            }[op]
            stack.extend(reversed(pieces))
        return "".join(output)


def carry_circuits(graph, previous):
    """Copy only observed circuit dependencies into a new native context.

    Old observed locals are informational cells, never new legal local terms.
    """
    roots = [i for i in previous.roots if previous.nodes[i].kind == "cognitive"]
    if not roots:
        return graph
    needed, stack = set(), roots.copy()
    while stack:
        i = stack.pop()
        if i in needed:
            continue
        needed.add(i)
        stack.extend(previous.nodes[i].children)
    b = Builder()
    b.nodes = list(graph.nodes)
    b.index = {n: i for i, n in enumerate(graph.nodes)}
    mapping = {}
    for i, node in enumerate(previous.nodes):
        if i in needed:
            mapping[i] = b.add(node.kind, node.label, tuple(mapping[c] for c in node.children))
    return b.graph(tuple(dict.fromkeys((*graph.roots, *(mapping[i] for i in roots)))), graph.locals)
