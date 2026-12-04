"""Effective Lean environment. All search branches are whole proof states."""
from collections import Counter, deque
from dataclasses import dataclass,asdict
from hashlib import sha256
from itertools import islice
import json
import random
import sqlite3
from pathlib import Path
from lean_interact import Command, LeanServer, ProofStep
from structural_core import Graph,anti_unify,pattern_signature
from formal_core import LEAN_CORE

@dataclass(frozen=True)
class Task:
    statement: str
    imports: str = ""
    name: str = ""
    declaration: bool = False
    family: str = "external"
    witness: tuple[str,...] = ()
    intent: str = "prove"

    @property
    def target(self):
        return {"prove":self.statement,"refute":f"¬ ({self.statement})",
                "construct":self.statement}[self.intent]

    @property
    def key(self):
        return sha256(json.dumps([self.imports,self.target,self.declaration,self.intent],
                                 ensure_ascii=False).encode()).hexdigest()

    def prefix(self, name):
        declaration_kind="noncomputable def" if self.intent=="construct" else "theorem"
        if self.declaration:
            if self.intent=="refute":
                raise ValueError("refutation requires an explicit proposition")
            return f"{declaration_kind} {name} {self.statement}"
        return f"{declaration_kind} {name} : {self.target}"

def generate(seed, depth, family="logic",max_arity=2):
    """Procedural tasks only, no human theorem corpus or pretrained weights."""
    if family in ("construction","object","refutation"):
        from construction import generate as generate_problem
        problem=generate_problem(seed,depth,max_arity)
        if family=="refutation":
            r=random.Random(seed)
            while True:
                unreachable=[i for i in range(len(problem.types)) if i not in problem.distance]
                if unreachable:break
                problem=generate_problem(r.getrandbits(64),depth,max_arity)
            goal=r.choice([i for i in unreachable if problem.producers[i]] or unreachable)
            statement,witness=problem.lean_countermodel(goal)
            return Task(statement,name=str(seed),family=family,witness=witness,intent="refute")
        statement,witness=problem.lean_problem("Type" if family=="object" else "Prop")
        return Task(statement,name=str(seed),family=family,witness=witness,
                    intent="construct" if family=="object" else "prove")
    r = random.Random(seed)
    if family == "arithmetic":
        n,m,k = (r.randrange(2**(depth+1)) for _ in range(3))
        patterns = [
            f"∀ x : Nat, x + {n} + {m} = x + ({n} + {m})",
            f"∀ x : Nat, x + {n} = {n} + x",
            f"∀ x y : Nat, x = y → x + {k} = y + {k}",
            f"({n} + {m}) + {k} = {n} + ({m} + {k})",
            f"∀ x : Nat, x * 0 + {n} = {n}",
        ]
        return Task(r.choice(patterns),name=str(seed),family=family)
    # Derive a proposition and a proof program together using a small grammar of
    # natural-deduction introductions. No library of human theorem examples.
    trace=[f"h{i}" for i in range(4)]
    atoms=tuple(trace)
    trace=[f"intro {v}" for v in atoms]
    def sample(n):
        if n<=0:return r.choice(atoms)
        return f"({sample(n-1)} {r.choice(('→','∧','∨'))} {sample(n-1)})"
    def derive(context,n):
        rule=r.choice(("hyp","intro","and","or")) if n>0 and context else ("hyp" if context else "intro")
        if rule=="hyp":
            name,typ=r.choice(context)
            trace.append(f"exact {name}")
            return typ
        if rule=="intro":
            typ=sample(r.randrange(depth+1))
            name=f"h{len(trace)}"
            trace.append(f"intro {name}")
            body=derive(context+[(name,typ)],max(0,n-1))
            return f"({typ} → {body})"
        if rule=="and":
            trace.append("apply And.intro")
            left=derive(context,n-1)
            right=derive(context,n-1)
            return f"({left} ∧ {right})"
        side=r.choice(("left","right"))
        trace.append("apply Or.inl" if side=="left" else "apply Or.inr")
        target=derive(context,n-1)
        alternative=sample(r.randrange(depth+1))
        return f"({target} ∨ {alternative})" if side=="left" else f"({alternative} ∨ {target})"
    result=derive([],depth)
    # The bound proposition variables in the statement match the generated intro names.
    return Task(f"∀ ({' '.join(atoms)} : Prop), {result}",name=str(seed),family=family,witness=tuple(trace))

@dataclass(frozen=True)
class State:
    handle: int
    goals: tuple[str,...]
    graph: Graph
    path: tuple[str,...] = ()
    eliminable: tuple[str,...] = ()

    @property
    def observation(self):
        return self.graph

@dataclass(frozen=True)
class Lemma:
    task: Task
    proof: tuple[str,...]
    graph: Graph

    @property
    def name(self):
        return "sl_" + self.task.key

    @property
    def source(self):
        return self.task.prefix(self.name) + " := by\n  " + "\n  ".join(self.proof)

class Library:
    """Persistent proof library with native SQLite FTS5 premise ranking."""
    def __init__(self,path=None,catalog=None):
        self.catalog=catalog
        self.entries={}
        self.ordered=[]
        self.patterns={}
        self.abstractions=deque()
        self.index=sqlite3.connect(":memory:")
        self.index.execute("CREATE VIRTUAL TABLE premises USING fts5(key UNINDEXED, body)")
        if path:
            for line in Path(path).read_text(encoding="utf8").splitlines():
                x=json.loads(line)
                self.insert(Lemma(Task(**x["task"]),tuple(x["proof"]),Graph.from_wire(x["graph"])),discover=False)
            patterns=Path(path).with_name("abstraction_candidates.jsonl")
            if patterns.exists():
                for line in patterns.read_text(encoding="utf8").splitlines():
                    row=json.loads(line)
                    self.patterns[pattern_signature(Graph.from_wire(row["graph"]))]=row
                    self.abstractions.extend(Task(**task) for task in row.get("proposals",()))
    def close(self):
        self.index.close()
        if self.catalog:self.catalog.close()
    def insert(self,lemma,discover=True):
        key=lemma.task.key
        if key not in self.entries:
            if discover:
                for other in self.retrieve(lemma.graph,self.entries,1):
                    a,b=lemma.graph,other.graph
                    if a.roots and b.roots:
                        # Anti-unify the target expression, not the goal handle or local names.
                        ai=a.nodes[a.roots[0]].children[0]
                        bi=b.nodes[b.roots[0]].children[0]
                        pattern,holes=anti_unify(a,ai,b,bi)
                        if holes and len(pattern.nodes)>1:
                            sig=pattern_signature(pattern)
                            if sig not in self.patterns:
                                # Generate the joint abstraction first, then its
                                # single-hole specializations. Both source sides
                                # are considered; shared holes are deduplicated.
                                proposals=[]
                                for source,side,side_index in ((lemma,a,0),(other,b,1)):
                                    closed=side.closed_nodes()
                                    indices=sorted({pair[side_index] for pair in holes.values()
                                                    if closed[pair[side_index]] and
                                                    side.nodes[pair[side_index]].kind!="sort"})
                                    groups=([indices] if len(indices)>1 else [])+[[i] for i in indices]
                                    # Prefer value holes over higher-order operator
                                    # holes, but retain the latter in the queue.
                                    groups.sort(key=lambda g:(not all(side.nodes[i].kind=="lit" for i in g),len(g)))
                                    for group in groups:
                                        suffix=" ".join(map(str,group))
                                        proposals.append(Task(f"sl_abstract {source.name} {suffix}",
                                                              name=f"{source.name}:{suffix}",family="abstraction",
                                                              intent="construct" if source.task.intent=="construct" else "prove"))
                                self.patterns[sig]=dict(graph=pattern.wire(),sources=[key,other.task.key],
                                                        status="syntactic_candidate",
                                                        proposals=[asdict(task) for task in proposals])
                                self.abstractions.extend(proposals)
            self.entries[key]=lemma
            self.ordered.append(lemma)
            self.index.execute("INSERT INTO premises(key,body) VALUES (?,?)",(key," ".join(lemma.graph.features())))
    def take_abstractions(self,seen,limit):
        tasks=[]
        local=set()
        while self.abstractions and len(tasks)<limit:
            task=self.abstractions.popleft()
            if task.key not in seen and task.key not in local:
                tasks.append(task)
                local.add(task.key)
        return tasks
    def add(self,task,proof,graph):
        if not task.imports and not task.declaration and task.family!="external":
            self.insert(Lemma(task,tuple(proof),graph))
    def iter_retrieve(self,observation,available):
        if not available:return
        terms=observation.features()
        if not terms:return
        query=" OR ".join('"'+t+'"' for t in terms)
        for key, in self.index.execute("SELECT key FROM premises WHERE premises MATCH ? ORDER BY rank",(query,)):
            if key in available:
                yield available[key]
    def retrieve(self,observation,available,limit):
        return tuple(islice(self.iter_retrieve(observation,available),limit))
    def save(self,path):
        from dataclasses import asdict
        path=Path(path)
        pending=path.with_suffix(".tmp")
        with pending.open("w",encoding="utf8") as f:
            for x in self.ordered:
                f.write(json.dumps(dict(task=asdict(x.task),proof=x.proof,graph=x.graph.wire()),ensure_ascii=False)+"\n")
        pending.replace(path)
        patterns=path.with_name("abstraction_candidates.jsonl")
        pending=patterns.with_suffix(".tmp")
        with pending.open("w",encoding="utf8") as f:
            for x in self.patterns.values():
                f.write(json.dumps(x,ensure_ascii=False)+"\n")
        pending.replace(patterns)

def actions(state,lemmas=()):
    """Use exact reductions and native structural construction references."""
    graph=state.graph
    name_counts=Counter(n for n in graph.locals if n.isidentifier())
    names=tuple(n for n,c in name_counts.items() if c==1)
    goal=graph.nodes[graph.roots[0]]
    target_id=goal.children[0]
    target=graph.nodes[target_id]
    fresh="h"+str(len(state.path))
    while fresh in name_counts:fresh+="_"
    for local_id in goal.children[1:]:
        local=graph.nodes[local_id]
        name=local.label.split(":",1)[0]
        if local.kind=="local" and local.children[0]==target_id and name_counts[name]==1:
            return ("exact "+name,)
    if not state.path and len(graph.roots)==1 and target.kind=="forall":
        from construction import horn_certificate
        cert=horn_certificate(graph,target_id)
        if cert:return (cert,)
    if target.kind=="forall":return ("intro "+fresh,)
    i=target_id
    args=[]
    while graph.nodes[i].kind=="app":
        i,arg=graph.nodes[i].children
        args.append(arg)
    n=graph.nodes[i]
    if not state.path and len(graph.roots)==1 and n.kind=="const" and n.label.split(":",1)[0]=="Not" and len(args)==1:
        from construction import horn_certificate
        cert=horn_certificate(graph,args[0],refute=True)
        if cert:return (cert,)
    if n.kind=="const" and n.label.split(":",1)[0]=="Eq" and len(args)>=2 and args[0]==args[1]:
        return ("rfl",)
    result=["apply "+graph.nodes[i].label for i in graph.roots if graph.nodes[i].kind=="premise"]
    result.extend(("assumption","rfl","intro "+fresh,"decide","contradiction","simp",
                   "exact default","infer_instance","solve_by_elim"))
    result.extend("apply "+n for n in names)
    eliminable=set(state.eliminable)
    result.extend(f"{op} {n}" for n in names if n in eliminable for op in ("cases","induction"))
    if any(n.kind=="const" and n.label.split(":",1)[0]=="Nat" for n in graph.nodes):
        result.append("omega")
    result.extend(premise_actions(lemmas))
    return tuple(dict.fromkeys(result))


def premise_actions(lemmas):
    return tuple(dict.fromkeys("apply "+l.name for l in lemmas))


def errors(response):
    return (response.__class__.__name__=="LeanError" or
            any(m.severity=="error" for m in (getattr(response,"messages",None) or [])))

class RejectedConjecture(RuntimeError):
    """A generated candidate is not a well-formed proposition."""


class Environment:
    def __init__(self,config,timeout=None):
        self.server=LeanServer(config)
        self.timeout=timeout
        self.bases={}
    def run(self,query,allow_tactic_failure=False):
        response=self.server.run(query,timeout=self.timeout)
        if response.__class__.__name__=="LeanError":
            if not (allow_tactic_failure and response.message.startswith("Lean error:")):
                raise RuntimeError(response.message)
        return response
    def close(self):
        self.server.kill()
    def start(self,task,lemmas=()):
        self.task=task
        self.axioms=()
        self.verified_env=None
        # Incremental per-header certified environments; reuse only session-local handles.
        if not self.server.is_alive():
            self.server.restart()
            self.bases.clear()
        if task.imports not in self.bases:
            response=self.run(Command(cmd="import Lean\n"+task.imports+"\n"+LEAN_CORE))
            if errors(response):raise RuntimeError(str(response))
            base=response.env
            self.bases[task.imports]=(base,{},0)
        base,accepted,cursor=self.bases[task.imports]
        # The shared library is append-only during a run; each worker consumes
        # the suffix it has not installed, rather than rescanning all entries.
        for lemma in lemmas[cursor:]:
            response=self.run(Command(cmd=lemma.source,env=base))
            cursor+=1
            if not errors(response) and not getattr(response,"sorries",[]):
                base=response.env
                accepted[lemma.task.key]=lemma
            self.bases[task.imports]=(base,accepted,cursor)
        self.base=base
        self.lemmas=accepted
        response=self.run(Command(cmd=task.prefix("research_goal")+" := by sorry",env=base))
        if errors(response) and task.family=="abstraction":
            raise RejectedConjecture(str(response))
        if errors(response) or len(getattr(response,"sorries",[]))!=1:
            raise RuntimeError(str(response))
        s=response.sorries[0]
        return self.observe(s.proof_state,(s.goal,),())
    def export_declaration(self,name):
        # The caller supplies a trusted, fully qualified Lean declaration name.
        # Keep projection separate from proof-state transitions; no new theorem
        # or premise is created by this operation.
        response=self.run(Command(cmd="#sl_export "+name,env=self.base))
        if errors(response):
            raise RuntimeError(str(response))
        return self.graph_from_response(response)

    @staticmethod
    def payload_from_response(response):
        for msg in response.messages:
            if "SLGRAPH:" in msg.data:
                payload=msg.data.split("SLGRAPH:",1)[1]
                return json.loads(payload)
        raise RuntimeError("Lean did not return a native expression graph")

    @staticmethod
    def graph_from_response(response):
        return Graph.from_wire(Environment.payload_from_response(response))

    @staticmethod
    def state_from_response(response,handle,goals,path):
        payload=Environment.payload_from_response(response)
        return State(handle,tuple(goals),Graph.from_wire(payload),path,tuple(payload["eliminable"]))

    def observe(self,handle,goals,path):
        response=self.run(ProofStep(tactic="sl_observe",proof_state=handle))
        if errors(response):raise RuntimeError(str(response))
        return self.state_from_response(response,handle,goals,path)
    def expand(self,state,action):
        response=self.run(ProofStep(tactic="sl_step "+action,proof_state=state.handle),allow_tactic_failure=True)
        if errors(response) or getattr(response,"proof_state",None) is None or response.proof_status.startswith("Error"):
            return None,False
        path=state.path+(action,)
        if response.goals:
            return self.state_from_response(response,response.proof_state,response.goals,path),False
        child=State(response.proof_state,(),Graph((),()),path)
        proof="\n  ".join(child.path)
        verified=self.run(Command(cmd=self.task.prefix("research_verified")+" := by\n  "+proof,env=self.base))
        success=not errors(verified) and not getattr(verified,"sorries",[]) and not any("sorry" in m.data.lower() for m in getattr(verified,"messages",[]))
        if not success:
            return None,False
        # Check the actual theorem's transitive axioms, including library dependencies.
        audit=self.run(Command(cmd="#print axioms research_verified",env=verified.env))
        if errors(audit) or any("sorryAx" in m.data for m in getattr(audit,"messages",[])):
            return None,False
        self.axioms=tuple(m.data for m in audit.messages)
        self.verified_env=verified.env
        return child,True


def export_discovery(task, proof, lemmas, output):
    """Materialize the same formal context and accepted proof used for replay.

    Called only after successful kernel replay and axiom audit. The explicit
    environment is preserved, rather than guessing dependencies from tactic text.
    """
    directory = Path(output) / "discoveries"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (task.key + ".lean")
    sections = ["import Lean", task.imports, LEAN_CORE]
    sections.extend(lemma.source for lemma in lemmas.values())
    sections.extend((task.prefix("research_verified") + " := by\n  " +
                     "\n  ".join(proof), "#print axioms research_verified"))
    path.write_text("\n\n".join(sections) + "\n", encoding="utf8")
    return path
